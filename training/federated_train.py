from __future__ import annotations

import argparse
from pathlib import Path
import os

import torch

from datasets.poi_encoder import POIEncoder
from federated.client import train_client_from_global
from federated.server import aggregate_client_updates, save_checkpoint
from models.cpf_poi import CPFPOIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_ROOT = Path(
    os.environ.get(
        "CPF_FEDAVG_CHECKPOINT_ROOT",
        str(PROJECT_ROOT / "checkpoints" / "fedavg"),
    )
)

CLIENT_TRAIN_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
    / "train"
)


def build_model() -> CPFPOIModel:
    """
    Build the initial global CPF-POI model.
    """

    encoder = POIEncoder()

    model = CPFPOIModel(
        num_pois=encoder.num_pois,
        poi_coordinates=encoder.coordinates,
        poi_embedding_dim=128,
        time_embedding_dim=128,
        hidden_dim=512,
        temporal_decay=0.1,
        spatial_decay=1000.0,
    )

    return model


def get_client_ids() -> list[int]:
    """
    Read all available client IDs from the training directory.
    """

    if not CLIENT_TRAIN_ROOT.exists():
        raise RuntimeError(
            f"Client train directory does not exist:\n"
            f"{CLIENT_TRAIN_ROOT}"
        )

    client_ids: list[int] = []

    for path in CLIENT_TRAIN_ROOT.glob("user_*.csv"):
        try:
            user_id = int(path.stem.split("_")[1])
            client_ids.append(user_id)
        except (IndexError, ValueError):
            continue

    return sorted(client_ids)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FedAvg training on GeoLife clients."
    )

    # Number of FL rounds
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of federated rounds.",
    )

    # Local optimization
    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
        help="Number of local training epochs per client per round.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Local training batch size.",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Local Adam learning rate.",
    )

    # 0 means all clients
    parser.add_argument(
        "--clients",
        type=int,
        default=0,
        help=(
            "Number of clients to use. "
            "0 means all available clients."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    return parser.parse_args()


def select_clients(
    all_clients: list[int],
    requested_clients: int,
) -> list[int]:
    """
    Select clients.

    requested_clients == 0
        -> use all clients

    requested_clients > 0
        -> use the first N clients
    """

    if requested_clients == 0:
        return all_clients

    if requested_clients < 0:
        raise ValueError("--clients must be >= 0.")

    if requested_clients > len(all_clients):
        raise ValueError(
            f"Requested {requested_clients} clients, "
            f"but only {len(all_clients)} are available."
        )

    return all_clients[:requested_clients]


def main() -> None:
    args = parse_args()

    if args.rounds <= 0:
        raise ValueError("--rounds must be > 0.")

    if args.local_epochs <= 0:
        raise ValueError("--local-epochs must be > 0.")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")

    if args.lr <= 0:
        raise ValueError("--lr must be > 0.")

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # ---------------------------------------------------------
    # Discover clients
    # ---------------------------------------------------------

    all_clients = get_client_ids()

    if not all_clients:
        raise RuntimeError(
            f"No client train files found in:\n"
            f"{CLIENT_TRAIN_ROOT}"
        )

    client_ids = select_clients(
        all_clients=all_clients,
        requested_clients=args.clients,
    )

    # ---------------------------------------------------------
    # Print configuration
    # ---------------------------------------------------------

    print("=" * 70)
    print("FedAvg Federated Training")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Available clients: {len(all_clients)}")
    print(f"Selected clients: {len(client_ids)}")
    print(f"Clients: {client_ids}")

    print(f"Rounds: {args.rounds}")
    print(f"Local epochs: {args.local_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Seed: {args.seed}")

    # ---------------------------------------------------------
    # Build initial global model
    # ---------------------------------------------------------

    global_model = build_model().to(device)

    # ---------------------------------------------------------
    # Create checkpoint directory
    # ---------------------------------------------------------

    CHECKPOINT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Federated training
    # ---------------------------------------------------------

    history: list[dict[str, float | int]] = []

    for round_number in range(1, args.rounds + 1):

        print()
        print(
            f"--- Round {round_number}/{args.rounds} ---"
        )

        updates = []

        # -----------------------------------------------------
        # Local client training
        # -----------------------------------------------------

        for client_index, user_id in enumerate(client_ids, start=1):

            update = train_client_from_global(
                global_model=global_model,
                user_id=user_id,
                device=device,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
            )

            updates.append(update)

            print(
                f"[{client_index:03d}/{len(client_ids):03d}] "
                f"Client {user_id:03d} | "
                f"samples={update.num_samples:,} | "
                f"loss={update.train_loss:.6f}"
            )

        # -----------------------------------------------------
        # Server-side FedAvg aggregation
        # -----------------------------------------------------

        global_model = aggregate_client_updates(
            global_model,
            updates,
        )

        # -----------------------------------------------------
        # Round statistics
        # -----------------------------------------------------

        total_samples = sum(
            update.num_samples
            for update in updates
        )

        if total_samples <= 0:
            raise RuntimeError(
                f"Round {round_number} produced zero samples."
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

        # -----------------------------------------------------
        # Save global checkpoint
        # -----------------------------------------------------

        checkpoint_path = (
            CHECKPOINT_ROOT
            / f"round_{round_number:03d}.pt"
        )

        save_checkpoint(
            model=global_model,
            path=checkpoint_path,
            round_number=round_number,
            client_ids=client_ids,
        )

        print(
            f"Checkpoint saved: {checkpoint_path}"
        )

        # -----------------------------------------------------
        # Save history in memory for this run
        # -----------------------------------------------------

        history.append(
            {
                "round": round_number,
                "clients": len(updates),
                "samples": total_samples,
                "weighted_train_loss": weighted_loss,
            }
        )

    # ---------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("FedAvg training finished")
    print("=" * 70)

    if history:
        final = history[-1]

        print(
            f"Final round: {int(final['round'])}"
        )
        print(
            f"Clients: {int(final['clients'])}"
        )
        print(
            f"Samples: {int(final['samples']):,}"
        )
        print(
            f"Final weighted train loss: "
            f"{float(final['weighted_train_loss']):.6f}"
        )


if __name__ == "__main__":
    main()