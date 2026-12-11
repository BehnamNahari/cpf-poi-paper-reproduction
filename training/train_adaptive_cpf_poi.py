from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from clustering.cpf_adaptive_clustering import (
    AdaptiveClusterer,
    StateDict,
    build_signatures,
    clone_state_dict,
)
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
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return {
            key: value.detach().cpu().clone()
            for key, value in payload["model_state_dict"].items()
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
    torch.save({"model_state_dict": clone_state_dict(state)}, path)


def client_state_path(root: Path, user_id: int) -> Path:
    return root / f"user_{user_id:03d}.pt"


def build_cluster_states_from_files(
    client_ids: list[int],
    client_root: Path,
    assignments: torch.Tensor,
    probabilities: torch.Tensor,
    num_clusters: int,
    fallback_state: StateDict,
) -> list[StateDict]:
    """Aggregate full personalized models without stacking them in RAM."""
    weight_sums = torch.zeros(num_clusters, dtype=torch.float64)
    accumulators: list[StateDict | None] = [None] * num_clusters
    reference_nonfloat = {
        key: value.detach().cpu().clone()
        for key, value in fallback_state.items()
        if not (torch.is_floating_point(value) or torch.is_complex(value))
    }

    for row, user_id in enumerate(client_ids):
        state = load_state(client_state_path(client_root, user_id))
        cluster_id = int(assignments[row].item())
        weight = float(probabilities[row, cluster_id].item())
        weight_sums[cluster_id] += weight

        if accumulators[cluster_id] is None:
            accumulators[cluster_id] = {}
            for key, value in state.items():
                if torch.is_floating_point(value) or torch.is_complex(value):
                    accumulators[cluster_id][key] = torch.zeros_like(value, device="cpu")

        assert accumulators[cluster_id] is not None
        for key in accumulators[cluster_id].keys():
            accumulators[cluster_id][key].add_(
                state[key].detach().cpu(),
                alpha=weight,
            )

    cluster_states: list[StateDict] = []
    for cluster_id in range(num_clusters):
        if accumulators[cluster_id] is None or weight_sums[cluster_id].item() <= 1e-12:
            cluster_states.append(clone_state_dict(fallback_state))
            continue

        denominator = float(weight_sums[cluster_id].item())
        result: StateDict = {}
        for key, value in fallback_state.items():
            if key in accumulators[cluster_id]:
                result[key] = accumulators[cluster_id][key] / denominator
            else:
                result[key] = reference_nonfloat.get(
                    key,
                    value.detach().cpu().clone(),
                )
        cluster_states.append(result)

    return cluster_states


def collect_client_signatures(
    client_ids: list[int],
    client_root: Path,
    budget: int,
) -> torch.Tensor:
    states: list[StateDict] = []
    for user_id in client_ids:
        states.append(load_state(client_state_path(client_root, user_id)))

    signatures = build_signatures(states, budget=budget)
    del states
    gc.collect()
    return signatures


def initialize_client_states(
    client_ids: list[int],
    client_root: Path,
    initial_state: StateDict,
) -> None:
    client_root.mkdir(parents=True, exist_ok=True)
    # Every invocation of train_cpf_poi.py is a fresh run unless an explicit
    # resume protocol is implemented. Do not silently keep per-client states
    # from a previous run just because the same experiment label is reused.
    for user_id in client_ids:
        path = client_state_path(client_root, user_id)
        save_client_state(path, initial_state)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CPF-POI adaptive clustering + personalized alternative optimization."
    )
    parser.add_argument(
        "--sequence-file",
        required=True,
        help="Recovered sequence file, e.g. geolife_distance_recovered_sequences.npz",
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
        help="Local cluster-regularization coefficient. GeoLife hyperparameter analysis reports 1e-4.",
    )
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--cluster-lr", type=float, default=8e-2)
    parser.add_argument("--temperature", type=float, default=1e-2)
    parser.add_argument("--cluster-epochs", type=int, default=15)
    parser.add_argument("--signature-budget", type=int, default=8192)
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
    if args.clusters < 1:
        raise ValueError("--clusters must be >= 1")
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
        raise RuntimeError(f"No client train files found in {CLIENT_TRAIN_ROOT}")

    client_ids = all_clients if args.clients == 0 else all_clients[:args.clients]
    if args.clients > len(all_clients):
        raise ValueError(
            f"Requested {args.clients} clients, but only {len(all_clients)} are available."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    template_model = build_model().to(device)
    initial_state = clone_state_dict(template_model.state_dict())

    label_root = CHECKPOINT_ROOT / args.label
    client_root = label_root / "clients"
    label_root.mkdir(parents=True, exist_ok=True)
    initialize_client_states(client_ids, client_root, initial_state)

    # At the first iteration theta_k is initialized from the common model.
    cluster_states = [clone_state_dict(initial_state) for _ in range(args.clusters)]

    clusterer = AdaptiveClusterer(
        num_clusters=args.clusters,
        temperature=args.temperature,
        learning_rate=args.cluster_lr,
        epochs=args.cluster_epochs,
        signature_budget=args.signature_budget,
        seed=args.seed,
    )

    print("=" * 78)
    print("CPF-POI Adaptive Clustering + Personalized Training")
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
    print(f"Clusters K: {args.clusters}")
    print(f"Cluster LR: {args.cluster_lr}")
    print(f"Gumbel temperature: {args.temperature}")
    print(f"Cluster optimization epochs: {args.cluster_epochs}")
    print(f"Signature budget: {args.signature_budget}")
    print()

    for round_number in range(1, args.rounds + 1):
        print(f"--- Round {round_number}/{args.rounds} ---", flush=True)

        total_samples = 0
        total_train_loss = 0.0
        total_prediction_loss = 0.0
        total_reg_loss = 0.0

        for index, user_id in enumerate(client_ids, start=1):
            state_path = client_state_path(client_root, user_id)
            initial_client_state = load_state(state_path)
            assigned_cluster = 0
            if clusterer.gating_logits is not None and clusterer.gating_logits.shape[0] == len(client_ids):
                assigned_cluster = int(clusterer.gating_logits[index - 1].argmax().item())

            cluster_state = cluster_states[assigned_cluster]

            update = train_personalized_client(
                reference_model=template_model,
                initial_state=initial_client_state,
                cluster_state=cluster_state,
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

            total_samples += update.num_samples
            total_train_loss += update.train_loss * update.num_samples
            total_prediction_loss += update.prediction_loss * update.num_samples
            total_reg_loss += update.regularization_loss * update.num_samples

            print(
                f"Client {user_id:03d} ({index}/{len(client_ids)}) | "
                f"cluster={assigned_cluster} | "
                f"samples={update.num_samples:,} | "
                f"total={update.train_loss:.6f} | "
                f"CE={update.prediction_loss:.6f} | "
                f"reg={update.regularization_loss:.6f}",
                flush=True,
            )
            del initial_client_state, update
            gc.collect()

        weighted_total = total_train_loss / total_samples
        weighted_prediction = total_prediction_loss / total_samples
        weighted_reg = total_reg_loss / total_samples

        signatures = collect_client_signatures(
            client_ids=client_ids,
            client_root=client_root,
            budget=args.signature_budget,
        )

        (
            assignments,
            probabilities,
            gating_logits,
            loss_history,
        ) = clusterer.fit_from_signatures(signatures)

        cluster_states = build_cluster_states_from_files(
            client_ids=client_ids,
            client_root=client_root,
            assignments=assignments,
            probabilities=probabilities,
            num_clusters=args.clusters,
            fallback_state=initial_state,
        )

        cluster_sizes = torch.bincount(
            assignments,
            minlength=args.clusters,
        ).tolist()

        metadata = {
            "round": round_number,
            "client_ids": client_ids,
            "sequence_file": str(sequence_file),
            "label": args.label,
            "gamma": args.gamma,
            "num_clusters": args.clusters,
            "temperature": args.temperature,
            "cluster_learning_rate": args.cluster_lr,
            "cluster_epochs": args.cluster_epochs,
            "signature_budget": args.signature_budget,
            "assignments": assignments,
            "probabilities": probabilities,
            "gating_logits": gating_logits,
            "cluster_loss_history": loss_history,
            "cluster_sizes": cluster_sizes,
            "weighted_total_train_loss": weighted_total,
            "weighted_prediction_loss": weighted_prediction,
            "weighted_regularization_loss": weighted_reg,
        }
        torch.save(metadata, label_root / f"round_{round_number:03d}.pt")
        torch.save(metadata, label_root / "latest.pt")

        print(
            f"Round summary | samples={total_samples:,} | "
            f"total={weighted_total:.6f} | CE={weighted_prediction:.6f} | "
            f"reg={weighted_reg:.6f}"
        )
        print(
            f"Clustering loss: {loss_history[0]:.6f} -> {loss_history[-1]:.6f}"
        )
        print(f"Cluster sizes: {cluster_sizes}")
        print(f"Checkpoint metadata: {label_root / f'round_{round_number:03d}.pt'}")
        print(f"Personalized client states: {client_root}")
        print()

    print("=" * 78)
    print("CPF-POI training finished")
    print("=" * 78)


if __name__ == "__main__":
    main()
