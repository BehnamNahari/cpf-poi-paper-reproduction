
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import torch

from datasets.poi_encoder import POIEncoder
from federated.cfl import (
    optimal_bipartition,
    run_cfl_round,
    save_cfl_cluster_checkpoint,
)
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

FEDAVG_CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "fedavg"
CFL_CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "cfl"
RESULT_ROOT = PROJECT_ROOT / "results" / "cfl"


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
            f"Client train directory does not exist:\n"
            f"{CLIENT_TRAIN_ROOT}"
        )

    client_ids: list[int] = []

    for path in CLIENT_TRAIN_ROOT.glob("user_*.csv"):
        try:
            client_ids.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue

    return sorted(set(client_ids))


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
            f"but only {len(all_clients)} are available."
        )

    return all_clients[:requested_clients]


def load_checkpoint(
    model: CPFPOIModel,
    checkpoint_path: Path,
    device: torch.device,
) -> int:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Invalid checkpoint: expected a dictionary."
        )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            "Checkpoint does not contain 'model_state_dict'."
        )

    model.load_state_dict(checkpoint["model_state_dict"])

    return int(checkpoint.get("round", -1))


def save_assignments(
    assignments: dict[int, int],
    cluster_sizes: dict[int, int],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            ["user_id", "cluster_id", "cluster_size"]
        )

        for user_id in sorted(assignments):
            cluster_id = assignments[user_id]

            writer.writerow(
                [
                    user_id,
                    cluster_id,
                    cluster_sizes[cluster_id],
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clustered Federated Learning baseline for CPF-POI."
    )

    parser.add_argument(
        "--checkpoint-round",
        type=int,
        default=10,
        help=(
            "FedAvg checkpoint round used when "
            "--checkpoint-path is not specified."
        ),
    )

    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Explicit path to the initial FedAvg checkpoint.",
    )

    parser.add_argument(
        "--sequence-file",
        type=Path,
        required=True,
        help="Sequence NPZ used for CFL client training.",
    )

    parser.add_argument(
        "--label",
        type=str,
        required=True,
        help="Unique name for this run's output directories.",
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=0,
        help="Number of clients; 0 selects all clients.",
    )

    parser.add_argument(
        "--max-rounds-per-cluster",
        type=int,
        default=100,
        help=(
            "Maximum training rounds per cluster. "
            "If convergence is not reached, the last model is "
            "saved with status max_rounds_reached."
        ),
    )

    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument(
        "--epsilon1",
        type=float,
        default=4.0,
        help="CFL convergence threshold.",
    )

    parser.add_argument(
        "--epsilon2",
        type=float,
        default=5.0,
        help="CFL splitting threshold.",
    )

    parser.add_argument("--max-clusters", type=int, default=10)

    parser.add_argument(
        "--similarity-chunk-size",
        type=int,
        default=250_000,
        help="Number of parameters processed per similarity chunk.",
    )

    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    """Resolve relative paths from the project root."""
    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def validate_args(args: argparse.Namespace) -> None:
    if args.checkpoint_round <= 0:
        raise ValueError("--checkpoint-round must be > 0.")

    if args.clients < 0:
        raise ValueError("--clients must be >= 0.")

    if args.max_rounds_per_cluster <= 0:
        raise ValueError("--max-rounds-per-cluster must be > 0.")

    if args.local_epochs <= 0:
        raise ValueError("--local-epochs must be > 0.")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")

    if args.lr <= 0:
        raise ValueError("--lr must be > 0.")

    if args.epsilon1 <= 0:
        raise ValueError("--epsilon1 must be > 0.")

    if args.epsilon2 <= 0:
        raise ValueError("--epsilon2 must be > 0.")

    if args.max_clusters < 1:
        raise ValueError("--max-clusters must be >= 1.")

    if args.similarity_chunk_size <= 0:
        raise ValueError("--similarity-chunk-size must be > 0.")

    if (
        not args.label.strip()
        or args.label in {".", ".."}
        or Path(args.label).name != args.label
        or "/" in args.label
        or "\\" in args.label
    ):
        raise ValueError(
            "--label must be a non-empty directory name, "
            "not a path."
        )


def main() -> None:
    args = parse_args()
    validate_args(args)

    sequence_file = resolve_project_path(args.sequence_file)

    if not sequence_file.is_file():
        raise FileNotFoundError(
            f"Sequence file not found:\n{sequence_file}"
        )

    if args.checkpoint_path is not None:
        checkpoint_path = resolve_project_path(
            args.checkpoint_path
        )
    else:
        checkpoint_path = (
            FEDAVG_CHECKPOINT_ROOT
            / f"round_{args.checkpoint_round:03d}.pt"
        )

    # Isolate each run so previous results cannot be overwritten.
    run_checkpoint_root = CFL_CHECKPOINT_ROOT / args.label
    run_result_root = RESULT_ROOT / args.label

    if run_checkpoint_root.exists():
        raise FileExistsError(
            "CFL checkpoint output directory already exists. "
            "Choose a new --label or archive the old run first:\n"
            f"{run_checkpoint_root}"
        )

    if run_result_root.exists():
        raise FileExistsError(
            "CFL result output directory already exists. "
            "Choose a new --label or archive the old run first:\n"
            f"{run_result_root}"
        )

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    all_clients = get_client_ids()
    client_ids = select_clients(all_clients, args.clients)

    if not client_ids:
        raise RuntimeError("No clients selected.")

    print("=" * 70)
    print("Clustered Federated Learning")
    print("=" * 70)
    print(f"Run label: {args.label}")
    print(f"Device: {device}")
    print(f"Available clients: {len(all_clients)}")
    print(f"Selected clients: {len(client_ids)}")
    print(f"Sequence file: {sequence_file}")
    print(f"Starting checkpoint: {checkpoint_path}")
    print(f"epsilon1: {args.epsilon1}")
    print(f"epsilon2: {args.epsilon2}")
    print(f"Maximum clusters: {args.max_clusters}")
    print(f"Maximum rounds per cluster: {args.max_rounds_per_cluster}")
    print(f"Similarity chunk size: {args.similarity_chunk_size:,}")

    # ---------------------------------------------------------
    # Initial model
    # ---------------------------------------------------------
    initial_model = build_model().to(device)

    loaded_round = load_checkpoint(
        model=initial_model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print(f"Loaded checkpoint round: {loaded_round}")

    # Each record contains:
    # cluster_id, members, model, round, mean_norm, max_norm, converged
    final_clusters: list[
        tuple[
            int,
            list[int],
            CPFPOIModel,
            int,
            float,
            float,
            bool,
        ]
    ] = []

    split_count = 0
    next_cluster_id = 1

    def process_cluster(
        model: CPFPOIModel,
        members: list[int],
    ) -> None:
        nonlocal split_count
        nonlocal next_cluster_id

        if not members:
            raise RuntimeError("Cannot process an empty cluster.")

        if len(final_clusters) >= args.max_clusters:
            raise RuntimeError(
                "Maximum number of final clusters has been reached."
            )

        print()
        print("-" * 70)
        print(f"Processing cluster candidate: {len(members)} clients")
        print(f"Clients: {members}")

        current_model = deepcopy(model).to(device)
        converged_result = None
        result = None

        # Train until convergence or until the round limit is reached.
        for local_round in range(
            1,
            args.max_rounds_per_cluster + 1,
        ):
            print()
            print(
                f"Cluster FL round "
                f"{local_round}/{args.max_rounds_per_cluster}"
            )

            result = run_cfl_round(
                global_model=current_model,
                client_ids=members,
                device=device,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                round_number=local_round,
                convergence_threshold=args.epsilon1,
                similarity_chunk_size=args.similarity_chunk_size,
                sequence_file=sequence_file,
            )

            print(f"Mean update norm: {result.mean_update_norm:.6f}")
            print(f"Max update norm: {result.max_update_norm:.6f}")

            if result.converged:
                converged_result = result
                print("\nCFL CONVERGED")
                break

        # A non-converged cluster is no longer a fatal error.
        if converged_result is not None:
            result = converged_result
            did_converge = True
        else:
            if result is None:
                raise RuntimeError(
                    "No CFL round was executed for this cluster."
                )

            did_converge = False

            print()
            print("!" * 70)
            print(
                f"[CFL WARNING] Cluster with {len(members)} clients "
                f"did not converge within "
                f"{args.max_rounds_per_cluster} rounds."
            )
            print(
                "The latest trained model will be saved without "
                "claiming convergence."
            )
            print(f"Last round: {result.round_number}")
            print(
                f"Last mean update norm: "
                f"{result.mean_update_norm:.6f}"
            )
            print(
                f"Last max update norm: "
                f"{result.max_update_norm:.6f}"
            )
            print("!" * 70)

        # Split only if the cluster actually converged.
        # A non-converged cluster is finalized with its latest model.
        should_split = (
            did_converge
            and result.max_update_norm >= args.epsilon2
            and len(members) >= 2
            and split_count < args.max_clusters - 1
            and len(final_clusters) + 2 <= args.max_clusters
        )

        if should_split:
            c1_indices, c2_indices = optimal_bipartition(
                result.similarity_matrix
            )

            cluster_1 = [members[i] for i in c1_indices]
            cluster_2 = [members[i] for i in c2_indices]

            if not cluster_1 or not cluster_2:
                raise RuntimeError(
                    "CFL produced an empty child cluster."
                )

            if (set(cluster_1) | set(cluster_2)) != set(members):
                raise RuntimeError(
                    "Child clusters do not cover the parent cluster."
                )

            if set(cluster_1) & set(cluster_2):
                raise RuntimeError(
                    "Child clusters overlap."
                )

            split_count += 1

            print("\nCFL SPLIT")
            print(f"Parent size: {len(members)}")
            print(f"Child 1 size: {len(cluster_1)}")
            print(f"Child 2 size: {len(cluster_2)}")

            # Both children inherit the same parent model.
            process_cluster(current_model, cluster_1)
            process_cluster(current_model, cluster_2)
            return

        # Finalize either a converged cluster or a cluster that reached
        # its round limit. The status is preserved in the checkpoint.
        cluster_id = next_cluster_id
        next_cluster_id += 1

        final_clusters.append(
            (
                cluster_id,
                list(members),
                deepcopy(current_model).cpu(),
                result.round_number,
                result.mean_update_norm,
                result.max_update_norm,
                did_converge,
            )
        )

        status = "CONVERGED" if did_converge else "MAX_ROUNDS_REACHED"

        print(f"\nCFL FINALIZED cluster {cluster_id}")
        print(f"Clients: {len(members)}")
        print(f"Final round: {result.round_number}")
        print(f"Status: {status}")

    # ---------------------------------------------------------
    # Start recursive CFL
    # ---------------------------------------------------------
    process_cluster(initial_model, client_ids)

    # ---------------------------------------------------------
    # Validate final assignments before writing results
    # ---------------------------------------------------------
    assignments: dict[int, int] = {}
    cluster_sizes: dict[int, int] = {}

    for (
        cluster_id,
        members,
        _model,
        _round_number,
        _mean_update_norm,
        _max_update_norm,
        _converged,
    ) in final_clusters:
        cluster_sizes[cluster_id] = len(members)

        for user_id in members:
            if user_id in assignments:
                raise RuntimeError(
                    f"Client {user_id} appears in multiple clusters."
                )

            assignments[user_id] = cluster_id

    if set(assignments) != set(client_ids):
        missing = sorted(set(client_ids) - set(assignments))
        extra = sorted(set(assignments) - set(client_ids))

        raise RuntimeError(
            "Final assignments do not match selected clients. "
            f"Missing={missing}, extra={extra}"
        )

    # ---------------------------------------------------------
    # Save this run to its own directories
    # ---------------------------------------------------------
    run_checkpoint_root.mkdir(parents=True, exist_ok=False)
    run_result_root.mkdir(parents=True, exist_ok=False)

    for (
        cluster_id,
        members,
        model,
        round_number,
        mean_update_norm,
        max_update_norm,
        did_converge,
    ) in final_clusters:
        checkpoint_out = (
            run_checkpoint_root / f"cluster_{cluster_id:03d}.pt"
        )

        save_cfl_cluster_checkpoint(
            model=model,
            path=checkpoint_out,
            cluster_id=cluster_id,
            client_ids=members,
            round_number=round_number,
            mean_update_norm=mean_update_norm,
            max_update_norm=max_update_norm,
            converged=did_converge,
        )

    assignment_path = run_result_root / "cluster_assignments.csv"

    save_assignments(
        assignments=assignments,
        cluster_sizes=cluster_sizes,
        path=assignment_path,
    )

    # Save a separate human-readable convergence status report.
    status_path = run_result_root / "cluster_status.csv"

    with status_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "cluster_id",
                "num_clients",
                "last_round",
                "mean_update_norm",
                "max_update_norm",
                "converged",
                "status",
            ]
        )

        for (
            cluster_id,
            members,
            _model,
            round_number,
            mean_update_norm,
            max_update_norm,
            did_converge,
        ) in final_clusters:
            writer.writerow(
                [
                    cluster_id,
                    len(members),
                    round_number,
                    f"{mean_update_norm:.8f}",
                    f"{max_update_norm:.8f}",
                    did_converge,
                    (
                        "converged"
                        if did_converge
                        else "max_rounds_reached"
                    ),
                ]
            )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------
    print()
    print("=" * 70)
    print("CFL training finished")
    print("=" * 70)
    print(f"Run label: {args.label}")
    print(f"Final clusters: {len(final_clusters)}")

    converged_count = sum(
        1 for item in final_clusters if item[6]
    )
    non_converged_count = len(final_clusters) - converged_count

    print(f"Converged clusters: {converged_count}")
    print(f"Non-converged clusters: {non_converged_count}")

    for (
        cluster_id,
        members,
        _model,
        round_number,
        mean_update_norm,
        max_update_norm,
        did_converge,
    ) in final_clusters:
        status = "converged" if did_converge else "max_rounds_reached"

        print(
            f"Cluster {cluster_id:03d} | "
            f"clients={len(members)} | "
            f"last_round={round_number} | "
            f"mean_norm={mean_update_norm:.6f} | "
            f"max_norm={max_update_norm:.6f} | "
            f"status={status}"
        )

    print(f"\nAssignments saved to:\n{assignment_path}")
    print(f"Cluster status report saved to:\n{status_path}")
    print(f"Cluster checkpoints saved to:\n{run_checkpoint_root}")


if __name__ == "__main__":
    main()