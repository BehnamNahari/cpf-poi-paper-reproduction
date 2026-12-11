from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from models.cpf_poi import CPFPOIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLIENT_TEST_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
    / "test"
)

RESULT_ROOT = PROJECT_ROOT / "results" / "noise"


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
    """Return sorted user IDs that have test split files."""
    ids: list[int] = []

    for path in CLIENT_TEST_ROOT.glob("user_*.csv"):
        try:
            ids.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue

    return sorted(set(ids))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a CPF-POI checkpoint on an alternate sequence file. "
            "Optionally evaluate an explicit list of client IDs."
        )
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the model checkpoint.",
    )

    parser.add_argument(
        "--sequence-file",
        required=True,
        help="Path to the sequence NPZ file.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=0,
        help=(
            "Number of initial sorted clients to evaluate. "
            "0 means all clients. Ignored when --client-ids is supplied."
        ),
    )

    parser.add_argument(
        "--client-ids",
        type=str,
        default=None,
        help=(
            "Comma-separated explicit user IDs, e.g. 0,1,2. "
            "When supplied, only these users are evaluated."
        ),
    )

    parser.add_argument(
        "--label",
        required=True,
        help="Prefix for output filenames.",
    )

    return parser.parse_args()


def select_client_ids(args: argparse.Namespace) -> list[int]:
    """Resolve and validate the requested test client IDs."""
    all_clients = get_client_ids()
    available_clients = set(all_clients)

    if args.client_ids is not None:
        try:
            client_ids = sorted(
                {
                    int(item.strip())
                    for item in args.client_ids.split(",")
                    if item.strip()
                }
            )
        except ValueError as exc:
            raise ValueError(
                "--client-ids must contain comma-separated integers."
            ) from exc

        if not client_ids:
            raise ValueError("--client-ids cannot be empty.")

        missing_ids = sorted(set(client_ids) - available_clients)

        if missing_ids:
            raise ValueError(
                "No test split files found for user IDs: "
                f"{missing_ids}"
            )

        return client_ids

    if args.clients < 0:
        raise ValueError("--clients must be >= 0.")

    if args.clients == 0:
        return all_clients

    if args.clients > len(all_clients):
        raise ValueError(
            f"Requested {args.clients} clients, but only "
            f"{len(all_clients)} test files exist."
        )

    return all_clients[: args.clients]


def evaluate_client(
    model: CPFPOIModel,
    user_id: int,
    sequence_file: Path,
    device: torch.device,
    batch_size: int,
) -> dict[str, float | int]:
    """Evaluate one client's test samples."""
    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="test",
        sequence_file=sequence_file,
    )

    if len(dataset) == 0:
        return {
            "user_id": user_id,
            "samples": 0,
            "loss": 0.0,
            "acc1": 0.0,
            "acc5": 0.0,
            "mrr": 0.0,
        }

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    total_loss = 0.0
    total_acc1 = 0
    total_acc5 = 0
    total_reciprocal_rank = 0.0
    total_samples = 0

    model.eval()

    with torch.no_grad():
        for batch in loader:
            poi_ids, time_ids, timestamps, coordinates, targets = batch

            poi_ids = poi_ids.to(device)
            time_ids = time_ids.to(device)
            timestamps = timestamps.to(device)
            coordinates = coordinates.to(device)
            targets = targets.to(device)

            logits = model(
                poi_ids=poi_ids,
                time_ids=time_ids,
                timestamps=timestamps,
                coordinates=coordinates,
            )

            loss = F.cross_entropy(
                logits,
                targets,
                reduction="sum",
            )
            total_loss += float(loss.item())

            top5 = torch.topk(
                logits,
                k=min(5, logits.size(1)),
                dim=1,
            ).indices

            total_acc1 += int(
                (top5[:, 0] == targets).sum().item()
            )

            total_acc5 += int(
                (top5 == targets.unsqueeze(1))
                .any(dim=1)
                .sum()
                .item()
            )

            sorted_indices = torch.argsort(
                logits,
                dim=1,
                descending=True,
            )

            positions = (
                sorted_indices == targets.unsqueeze(1)
            ).nonzero(as_tuple=False)

            reciprocal = torch.zeros(
                targets.size(0),
                dtype=torch.float64,
                device=targets.device,
            )

            reciprocal[positions[:, 0]] = (
                1.0 / (positions[:, 1].double() + 1.0)
            )

            total_reciprocal_rank += float(
                reciprocal.sum().item()
            )

            total_samples += targets.size(0)

    return {
        "user_id": user_id,
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "acc1": total_acc1 / total_samples,
        "acc5": total_acc5 / total_samples,
        "mrr": total_reciprocal_rank / total_samples,
    }


def calculate_summary(
    rows: list[dict[str, float | int]],
) -> dict[str, float | int]:
    """Calculate sample-weighted micro and per-client macro metrics."""
    valid_rows = [
        row for row in rows
        if int(row["samples"]) > 0
    ]

    if not valid_rows:
        return {
            "total_clients_requested": len(rows),
            "clients_with_test_samples": 0,
            "clients_without_test_samples": len(rows),
            "total_test_samples": 0,
            "micro_loss": 0.0,
            "micro_acc1": 0.0,
            "micro_acc5": 0.0,
            "micro_mrr": 0.0,
            "macro_loss": 0.0,
            "macro_acc1": 0.0,
            "macro_acc5": 0.0,
            "macro_mrr": 0.0,
        }


    total_samples = sum(
        int(row["samples"]) for row in valid_rows
    )

    micro_metrics: dict[str, float] = {}

    for metric in ("loss", "acc1", "acc5", "mrr"):
        micro_metrics[metric] = sum(
            float(row[metric]) * int(row["samples"])
            for row in valid_rows
        ) / total_samples

    macro_metrics: dict[str, float] = {}

    for metric in ("loss", "acc1", "acc5", "mrr"):
        macro_metrics[metric] = sum(
            float(row[metric]) for row in valid_rows
        ) / len(valid_rows)

    return {
        "total_clients_requested": len(rows),
        "clients_with_test_samples": len(valid_rows),
        "clients_without_test_samples": len(rows) - len(valid_rows),
        "total_test_samples": total_samples,
        "micro_loss": micro_metrics["loss"],
        "micro_acc1": micro_metrics["acc1"],
        "micro_acc5": micro_metrics["acc5"],
        "micro_mrr": micro_metrics["mrr"],
        "macro_loss": macro_metrics["loss"],
        "macro_acc1": macro_metrics["acc1"],
        "macro_acc5": macro_metrics["acc5"],
        "macro_mrr": macro_metrics["mrr"],
    }


def save_client_results(
    rows: list[dict[str, float | int]],
    output_path: Path,
) -> None:
    """Save per-client metrics to CSV."""
    fieldnames = [
        "user_id",
        "samples",
        "loss",
        "acc1",
        "acc5",
        "mrr",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def save_summary(
    summary: dict[str, float | int],
    output_path: Path,
) -> None:
    """Save micro/macro metrics and evaluation counts."""
    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write("CPF-POI Evaluation Summary\n")
        file.write("=" * 50 + "\n\n")

        file.write(
            f"Clients requested: "
            f"{summary['total_clients_requested']}\n"
        )
        file.write(
            f"Clients with test samples: "
            f"{summary['clients_with_test_samples']}\n"
        )
        file.write(
            f"Clients without test samples: "
            f"{summary['clients_without_test_samples']}\n"
        )
        file.write(
            f"Total test samples: "
            f"{summary['total_test_samples']}\n"
        )

        file.write("\nMicro metrics (sample-weighted)\n")
        file.write("-" * 35 + "\n")

        for metric in ("loss", "acc1", "acc5", "mrr"):
            file.write(
                f"{metric}: {summary[f'micro_{metric}']:.8f}\n"
            )

        file.write("\nMacro metrics (mean across clients with samples)\n")
        file.write("-" * 45 + "\n")

        for metric in ("loss", "acc1", "acc5", "mrr"):
            file.write(
                f"{metric}: {summary[f'macro_{metric}']:.8f}\n"
            )


def main() -> None:
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero.")

    checkpoint = Path(args.checkpoint)

    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint

    checkpoint = checkpoint.resolve()

    sequence_file = Path(args.sequence_file)

    if not sequence_file.is_absolute():
        sequence_file = PROJECT_ROOT / sequence_file

    sequence_file = sequence_file.resolve()

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    if not sequence_file.exists():
        raise FileNotFoundError(
            f"Sequence file not found: {sequence_file}"
        )

    client_ids = select_client_ids(args)

    if not client_ids:
        raise RuntimeError(
            f"No test client files found in {CLIENT_TEST_ROOT}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_model().to(device)

    checkpoint_data = torch.load(
        checkpoint,
        map_location=device,
    )

    if "model_state_dict" not in checkpoint_data:
        raise RuntimeError(
            "Checkpoint has no model_state_dict."
        )

    model.load_state_dict(
        checkpoint_data["model_state_dict"]
    )

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    client_output = (
        RESULT_ROOT / f"{args.label}_clients.csv"
    )

    summary_output = (
        RESULT_ROOT / f"{args.label}_summary.txt"
    )

    print("=" * 70)
    print("CPF-POI Evaluation on Alternate Sequence File")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Sequence file: {sequence_file}")
    print(f"Clients: {len(client_ids)}")
    print(f"Batch size: {args.batch_size}")

    rows: list[dict[str, float | int]] = []

    for index, user_id in enumerate(client_ids, start=1):
        result = evaluate_client(
            model=model,
            user_id=user_id,
            sequence_file=sequence_file,
            device=device,
            batch_size=args.batch_size,
        )

        rows.append(result)

        if result["samples"] == 0:
            print(
                f"[{index:03d}/{len(client_ids)}] "
                f"Client {user_id:03d} | NO TEST SAMPLES"
            )
        else:
            print(
                f"[{index:03d}/{len(client_ids)}] "
                f"Client {user_id:03d} | "
                f"samples={result['samples']} | "
                f"Acc@1={result['acc1']:.6f} | "
                f"Acc@5={result['acc5']:.6f} | "
                f"MRR={result['mrr']:.6f}"
            )

    summary = calculate_summary(rows)

    save_client_results(
        rows=rows,
        output_path=client_output,
    )

    save_summary(
        summary=summary,
        output_path=summary_output,
    )

    print()
    print("=" * 70)
    print("Evaluation Summary")
    print("=" * 70)

    print(
        f"Clients requested: "
        f"{summary['total_clients_requested']}"
    )
    print(
        f"Clients with test samples: "
        f"{summary['clients_with_test_samples']}"
    )
    print(
        f"Clients without test samples: "
        f"{summary['clients_without_test_samples']}"
    )
    print(
        f"Total test samples: "
        f"{summary['total_test_samples']}"
    )

    print("\nMicro metrics:")
    print(f"Loss:  {summary['micro_loss']:.6f}")
    print(f"Acc@1: {summary['micro_acc1']:.6%}")
    print(f"Acc@5: {summary['micro_acc5']:.6%}")
    print(f"MRR:   {summary['micro_mrr']:.6f}")

    print("\nMacro metrics:")
    print(f"Loss:  {summary['macro_loss']:.6f}")
    print(f"Acc@1: {summary['macro_acc1']:.6%}")
    print(f"Acc@5: {summary['macro_acc5']:.6%}")
    print(f"MRR:   {summary['macro_mrr']:.6f}")

    print()
    print(f"Client results saved to: {client_output}")
    print(f"Summary saved to: {summary_output}")


if __name__ == "__main__":
    main()
