
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from datasets.poi_encoder import POIEncoder
from federated.personalized_client import train_personalized_client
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

CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "cpf_poi"

StateDict = dict[str, torch.Tensor]


def clone_state_dict(state: StateDict) -> StateDict:
    """Return an independent CPU copy of a model state dictionary."""
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
    }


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


def load_state(path: Path) -> StateDict:
    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]

        return {
            key: value.detach().cpu().clone()
            for key, value in state.items()
            if isinstance(value, torch.Tensor)
        }

    if isinstance(payload, dict):
        return {
            key: value.detach().cpu().clone()
            for key, value in payload.items()
            if isinstance(value, torch.Tensor)
        }

    raise ValueError(f"Unsupported state checkpoint: {path}")


def save_client_state(path: Path, state: StateDict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {"model_state_dict": clone_state_dict(state)},
        path,
    )


def client_state_path(root: Path, user_id: int) -> Path:
    return root / f"user_{user_id:03d}.pt"


def initialize_client_states(
    client_ids: list[int],
    client_root: Path,
    initial_state: StateDict,
) -> None:
    """Initialize a fresh experiment; do not reuse states from old runs."""
    client_root.mkdir(parents=True, exist_ok=True)

    for user_id in client_ids:
        path = client_state_path(client_root, user_id)
        save_client_state(path, initial_state)


def build_global_reference(
    client_ids: list[int],
    client_root: Path,
    client_sample_counts: dict[int, int],
    fallback_state: StateDict,
) -> StateDict:
    """
    Build one shared reference model using sample-weighted averaging.

    Adaptive clustering is not used. Each client contributes according
    to the number of training examples processed during the current round.
    """
    total_weight = sum(
        client_sample_counts.get(user_id, 0)
        for user_id in client_ids
    )

    if total_weight <= 0:
        raise ValueError(
            "Cannot build global reference: total client weight is zero."
        )

    accumulators: dict[str, torch.Tensor] = {}
    reference_nonfloat = {
        key: value.detach().cpu().clone()
        for key, value in fallback_state.items()
        if not (
            torch.is_floating_point(value)
            or torch.is_complex(value)
        )
    }

    for user_id in client_ids:
        sample_count = client_sample_counts.get(user_id, 0)

        if sample_count <= 0:
            continue

        state_path = client_state_path(client_root, user_id)
        state = load_state(state_path)
        weight = sample_count / total_weight

        for key, value in state.items():
            if not (
                torch.is_floating_point(value)
                or torch.is_complex(value)
            ):
                continue

            value_cpu = value.detach().cpu()

            if key not in accumulators:
                accumulators[key] = torch.zeros_like(value_cpu)

            accumulators[key].add_(value_cpu, alpha=weight)

        del state

    result: StateDict = {}

    for key, fallback_value in fallback_state.items():
        if key in accumulators:
            result[key] = accumulators[key]
        elif key in reference_nonfloat:
            result[key] = reference_nonfloat[key]
        else:
            result[key] = fallback_value.detach().cpu().clone()

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CPF-POI ablation: personalized local training without "
            "adaptive clustering, using one shared reference model."
        )
    )

    parser.add_argument(
        "--sequence-file",
        required=True,
        help="Path to the input sequence NPZ file.",
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--gamma",
        type=float,
        default=1e-4,
        help="Regularization coefficient for the shared reference model.",
    )
    parser.add_argument("--clients", type=int, default=0)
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
    if args.gamma < 0:
        raise ValueError("--gamma must be >= 0")
    if args.clients < 0:
        raise ValueError("--clients must be >= 0")

    torch.manual_seed(args.seed)

    sequence_file = Path(args.sequence_file)

    if not sequence_file.is_absolute():
        sequence_file = PROJECT_ROOT / sequence_file

    sequence_file = sequence_file.resolve()

    if not sequence_file.exists():
        raise FileNotFoundError(
            f"Sequence file not found: {sequence_file}"
        )

    all_clients = get_client_ids()

    if not all_clients:
        raise RuntimeError(
            f"No client train files found in {CLIENT_TRAIN_ROOT}"
        )

    if args.clients > len(all_clients):
        raise ValueError(
            f"Requested {args.clients} clients, "
            f"but only {len(all_clients)} are available."
        )

    client_ids = (
        all_clients
        if args.clients == 0
        else all_clients[:args.clients]
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    template_model = build_model().to(device)
    initial_state = clone_state_dict(template_model.state_dict())

    label_root = CHECKPOINT_ROOT / args.label
    client_root = label_root / "clients"

    label_root.mkdir(parents=True, exist_ok=True)

    initialize_client_states(
        client_ids=client_ids,
        client_root=client_root,
        initial_state=initial_state,
    )

    # All clients use one shared reference. Initially it is the common model.
    global_reference = clone_state_dict(initial_state)

    print("=" * 78)
    print("CPF-POI Ablation: No Adaptive Clustering")
    print("=" * 78)
    print(f"Device: {device}")
    print(f"Sequence file: {sequence_file}")
    print(f"Clients: {len(client_ids)}")
    print(f"Client IDs: {client_ids}")
    print(f"Rounds: {args.rounds}")
    print(f"Local epochs: {args.local_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Local LR: {args.lr}")
    print(f"Gamma: {args.gamma}")
    print("Adaptive clustering: disabled")
    print("Shared reference: sample-weighted client average")
    print()

    for round_number in range(1, args.rounds + 1):
        print(
            f"--- Round {round_number}/{args.rounds} ---",
            flush=True,
        )

        total_samples = 0
        total_train_loss = 0.0
        total_prediction_loss = 0.0
        total_reg_loss = 0.0

        client_sample_counts: dict[int, int] = {}

        for index, user_id in enumerate(client_ids, start=1):
            state_path = client_state_path(client_root, user_id)
            initial_client_state = load_state(state_path)

            update = train_personalized_client(
                reference_model=template_model,
                initial_state=initial_client_state,
                cluster_state=global_reference,
                user_id=user_id,
                device=device,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                gamma=args.gamma,
                sequence_file=sequence_file,
                round_number=round_number,
            )

            save_client_state(state_path, update.state_dict)

            client_sample_counts[user_id] = update.num_samples

            total_samples += update.num_samples
            total_train_loss += (
                update.train_loss * update.num_samples
            )
            total_prediction_loss += (
                update.prediction_loss * update.num_samples
            )
            total_reg_loss += (
                update.regularization_loss * update.num_samples
            )

            print(
                f"Client {user_id:03d} "
                f"({index}/{len(client_ids)}) | "
                f"samples={update.num_samples:,} | "
                f"total={update.train_loss:.6f} | "
                f"CE={update.prediction_loss:.6f} | "
                f"reg={update.regularization_loss:.6f}",
                flush=True,
            )

            del initial_client_state, update
            gc.collect()

        if total_samples <= 0:
            raise RuntimeError(
                f"Round {round_number} processed no training samples."
            )

        weighted_total = total_train_loss / total_samples
        weighted_prediction = total_prediction_loss / total_samples
        weighted_reg = total_reg_loss / total_samples

        # Update the single shared reference for the next round.
        global_reference = build_global_reference(
            client_ids=client_ids,
            client_root=client_root,
            client_sample_counts=client_sample_counts,
            fallback_state=initial_state,
        )

        # Retain useful metadata fields for experiment tracking.
        # There is one group only; no clustering optimization is performed.
        assignments = torch.zeros(
            len(client_ids),
            dtype=torch.long,
        )
        probabilities = torch.ones(
            (len(client_ids), 1),
            dtype=torch.float32,
        )
        gating_logits = torch.zeros(
            (len(client_ids), 1),
            dtype=torch.float32,
        )
        cluster_sizes = [len(client_ids)]

        metadata = {
            "round": round_number,
            "client_ids": client_ids,
            "sequence_file": str(sequence_file),
            "label": args.label,
            "gamma": args.gamma,
            "num_clusters": 1,
            "ablation": "no_adaptive_clustering_shared_reference",
            "reference_aggregation": "sample_weighted_average",
            "assignments": assignments,
            "probabilities": probabilities,
            "gating_logits": gating_logits,
            "cluster_sizes": cluster_sizes,
            "weighted_total_train_loss": weighted_total,
            "weighted_prediction_loss": weighted_prediction,
            "weighted_regularization_loss": weighted_reg,
            "seed": args.seed,
            "local_epochs": args.local_epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "processed_samples": total_samples,
        }

        round_checkpoint = label_root / f"round_{round_number:03d}.pt"

        torch.save(metadata, round_checkpoint)
        torch.save(metadata, label_root / "latest.pt")

        print(
            f"Round summary | samples={total_samples:,} | "
            f"total={weighted_total:.6f} | "
            f"CE={weighted_prediction:.6f} | "
            f"reg={weighted_reg:.6f}"
        )
        print(f"Reference model updated: yes")
        print(f"Groups: {cluster_sizes}")
        print(f"Checkpoint metadata: {round_checkpoint}")
        print(f"Personalized client states: {client_root}")
        print()

    print("=" * 78)
    print("CPF-POI no-clustering ablation finished")
    print("=" * 78)


if __name__ == "__main__":
    main()
