from __future__ import annotations

import argparse
from pathlib import Path

import torch

from datasets.poi_encoder import POIEncoder
from federated.recovered_client import train_client_from_global
from models.cpf_poi import CPFPOIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIENT_TRAIN_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
    / "train"
)
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "noise"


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
    ids: list[int] = []
    for path in CLIENT_TRAIN_ROOT.glob("user_*.csv"):
        try:
            ids.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(ids)


def fedavg_state_dict(
    updates,
    reference_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    total_samples = sum(x.num_samples for x in updates)
    if total_samples <= 0:
        raise ValueError("Total samples must be positive.")

    result: dict[str, torch.Tensor] = {}
    for key, reference_value in reference_state.items():
        if not (
            torch.is_floating_point(reference_value)
            or torch.is_complex(reference_value)
        ):
            result[key] = reference_value.detach().cpu().clone()
            continue

        value = torch.zeros_like(reference_value, device="cpu")
        for update in updates:
            weight = update.num_samples / total_samples
            value.add_(update.state_dict[key], alpha=weight)
        result[key] = value

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FedAvg training on a custom recovered/noisy sequence file."
    )
    parser.add_argument(
        "--sequence-file",
        required=True,
        help="Path to the alternate sequence .npz file.",
    )
    parser.add_argument(
        "--label",
        required=True,
        help="Experiment label, e.g. distance_recovered or random_recovered.",
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--clients",
        type=int,
        default=3,
        help="3 for smoke test; 0 means all available clients; otherwise first N real client IDs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    if args.local_epochs < 1:
        raise ValueError("--local-epochs must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.lr <= 0:
        raise ValueError("--lr must be > 0")
    if args.clients < 0:
        raise ValueError("--clients must be >= 0")

    torch.manual_seed(args.seed)

    sequence_file = Path(args.sequence_file)
    if not sequence_file.is_absolute():
        sequence_file = PROJECT_ROOT / sequence_file
    sequence_file = sequence_file.resolve()

    if not sequence_file.exists():
        raise FileNotFoundError(f"Sequence file not found: {sequence_file}")

    all_clients = get_client_ids()
    if not all_clients:
        raise RuntimeError(f"No client files found in {CLIENT_TRAIN_ROOT}")

    if args.clients == 0:
        client_ids = all_clients
    else:
        if args.clients > len(all_clients):
            raise ValueError(
                f"Requested {args.clients} clients, but only {len(all_clients)} are available."
            )
        client_ids = all_clients[: args.clients]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_model = build_model().to(device)

    output_dir = CHECKPOINT_ROOT / args.label
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FedAvg on Custom Sequence File")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Sequence file: {sequence_file}")
    print(f"Label: {args.label}")
    print(f"Clients: {client_ids}")
    print(f"Client count: {len(client_ids)}")
    print(f"Rounds: {args.rounds}")
    print(f"Local epochs: {args.local_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")

    for round_number in range(1, args.rounds + 1):
        print()
        print(f"--- Round {round_number}/{args.rounds} ---")

        updates = []
        for index, user_id in enumerate(client_ids, start=1):
            print(
                f"Training client {user_id:03d} "
                f"({index}/{len(client_ids)})",
                flush=True,
            )

            update = train_client_from_global(
                global_model=global_model,
                user_id=user_id,
                device=device,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                sequence_file=sequence_file,
            )
            updates.append(update)

            print(
                f"  samples={update.num_samples:,} | "
                f"loss={update.train_loss:.6f}"
            )

        reference_state = {
            key: value.detach().cpu().clone()
            for key, value in global_model.state_dict().items()
        }

        new_state = fedavg_state_dict(updates, reference_state)
        global_model.load_state_dict(new_state)

        total_samples = sum(x.num_samples for x in updates)
        weighted_loss = sum(
            x.train_loss * x.num_samples for x in updates
        ) / total_samples

        checkpoint_path = output_dir / f"round_{round_number:03d}.pt"
        torch.save(
            {
                "round": round_number,
                "client_ids": client_ids,
                "sequence_file": str(sequence_file),
                "label": args.label,
                "model_state_dict": global_model.state_dict(),
                "weighted_train_loss": weighted_loss,
            },
            checkpoint_path,
        )

        print(
            f"Aggregated | clients={len(updates)} | "
            f"samples={total_samples:,} | "
            f"weighted_loss={weighted_loss:.6f}"
        )
        print(f"Checkpoint: {checkpoint_path}")

    print()
    print("=" * 70)
    print("Training finished")
    print("=" * 70)


if __name__ == "__main__":
    main()
