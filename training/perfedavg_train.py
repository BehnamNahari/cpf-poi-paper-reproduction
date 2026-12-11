from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from datasets.poi_encoder import POIEncoder
from federated.client import (
    train_client_perfedavg_from_global,
)
from federated.server import (
    aggregate_client_updates,
    save_checkpoint,
)
from models.cpf_poi import CPFPOIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "perfedavg"
)

DEFAULT_SEQUENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "sequences"
    / "geolife_sequences.npz"
)

CLIENT_TRAIN_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
    / "train"
)


def resolve_project_path(path: Path) -> Path:
    """Resolve relative paths from the project root."""
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def build_model() -> CPFPOIModel:
    encoder = POIEncoder()

    return CPFPOIModel(
        num_pois=encoder.num_pois,
        poi_coordinates=encoder.coordinates,
        poi_embedding_dim=128,
        time_embedding_dim=128,
        hidden_dim=512,
        temporal_decay=0.1,
        spatial_decay=1000.0,
    )


def get_client_ids() -> list[int]:
    if not CLIENT_TRAIN_ROOT.exists():
        raise RuntimeError(
            "Client train directory does not exist:\n"
            f"{CLIENT_TRAIN_ROOT}"
        )

    client_ids: list[int] = []

    for path in CLIENT_TRAIN_ROOT.glob("user_*.csv"):
        try:
            client_ids.append(
                int(path.stem.split("_")[1])
            )
        except (IndexError, ValueError):
            continue

    return sorted(client_ids)


def select_clients(
    all_clients: list[int],
    requested_clients: int,
) -> list[int]:
    if requested_clients == 0:
        return all_clients

    if requested_clients < 0:
        raise ValueError("--clients must be >= 0.")

    if requested_clients > len(all_clients):
        raise ValueError(
            f"Requested {requested_clients} clients, "
            f"but only {len(all_clients)} exist."
        )

    return all_clients[:requested_clients]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="First-Order Per-FedAvg training."
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--inner-lr",
        type=float,
        default=1e-4,
        help="Per-FedAvg inner adaptation step alpha.",
    )

    parser.add_argument(
        "--meta-lr",
        type=float,
        default=1e-4,
        help="Per-FedAvg meta update step beta.",
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=0,
        help="0 = all available clients.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--sequence-file",
        type=Path,
        default=None,
        help=(
            "Path to the sequence NPZ file. "
            "Defaults to the clean GeoLife sequences."
        ),
    )

    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help=(
            "Directory for saving checkpoints. "
            "Defaults to checkpoints/perfedavg."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.rounds <= 0:
        raise ValueError("--rounds must be > 0.")

    if args.local_epochs <= 0:
        raise ValueError("--local-epochs must be > 0.")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")

    if args.inner_lr <= 0:
        raise ValueError("--inner-lr must be > 0.")

    if args.meta_lr <= 0:
        raise ValueError("--meta-lr must be > 0.")

    # Resolve the selected dataset.
    sequence_file = resolve_project_path(
        args.sequence_file
        if args.sequence_file is not None
        else DEFAULT_SEQUENCE_FILE
    )

    if not sequence_file.is_file():
        raise FileNotFoundError(
            f"Sequence file does not exist:\n{sequence_file}"
        )

    # Resolve the independent checkpoint directory.
    checkpoint_root = resolve_project_path(
        args.checkpoint_root
        if args.checkpoint_root is not None
        else DEFAULT_CHECKPOINT_ROOT
    )

    # GeoLifeClientDataset reads this environment variable.
    # Set it before any client dataset is instantiated.
    os.environ["CPF_SEQUENCE_FILE"] = str(
        sequence_file.resolve()
    )

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    all_clients = get_client_ids()

    if not all_clients:
        raise RuntimeError(
            "No client files found in:\n"
            f"{CLIENT_TRAIN_ROOT}"
        )

    client_ids = select_clients(
        all_clients,
        args.clients,
    )

    print("=" * 70)
    print("Per-FedAvg (FO) Federated Training")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Available clients: {len(all_clients)}")
    print(f"Selected clients: {len(client_ids)}")
    print(f"Rounds: {args.rounds}")
    print(f"Local epochs: {args.local_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Inner learning rate: {args.inner_lr}")
    print(f"Meta learning rate: {args.meta_lr}")
    print(f"Seed: {args.seed}")
    print(f"Sequence file: {sequence_file}")
    print(f"Checkpoint root: {checkpoint_root}")

    global_model = build_model().to(device)

    checkpoint_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for round_number in range(1, args.rounds + 1):
        print()
        print(
            f"--- Round {round_number}/{args.rounds} ---"
        )

        updates = []

        for index, user_id in enumerate(
            client_ids,
            start=1,
        ):
            update = train_client_perfedavg_from_global(
                global_model=global_model,
                user_id=user_id,
                device=device,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                inner_learning_rate=args.inner_lr,
                meta_learning_rate=args.meta_lr,
            )

            updates.append(update)

            print(
                f"[{index:03d}/{len(client_ids):03d}] "
                f"Client {user_id:03d} | "
                f"samples={update.num_samples:,} | "
                f"loss={update.train_loss:.6f}"
            )

        global_model = aggregate_client_updates(
            global_model,
            updates,
        )

        total_samples = sum(
            update.num_samples
            for update in updates
        )

        if total_samples <= 0:
            raise RuntimeError(
                "No training samples were processed."
            )

        weighted_loss = sum(
            update.train_loss * update.num_samples
            for update in updates
        ) / total_samples

        print(
            f"Aggregated | "
            f"clients={len(updates)} | "
            f"samples={total_samples:,} | "
            f"weighted_loss={weighted_loss:.6f}"
        )

        checkpoint_path = (
            checkpoint_root
            / f"round_{round_number:03d}.pt"
        )

        save_checkpoint(
            model=global_model,
            path=checkpoint_path,
            round_number=round_number,
            client_ids=client_ids,
        )

        print(f"Checkpoint saved: {checkpoint_path}")

    print()
    print("=" * 70)
    print("Per-FedAvg training finished")
    print("=" * 70)


if __name__ == "__main__":
    main()