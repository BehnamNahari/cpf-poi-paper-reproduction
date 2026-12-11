from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from models.cpf_poi import CPFPOIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "cpf_poi"
    / "distance_recovered_full"
    / "clients"
)
DEFAULT_SEQUENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "noisy"
    / "geolife"
    / "sequences"
    / "geolife_distance_recovered_sequences.npz"
)
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results" / "cpf_poi"


StateDict = Dict[str, torch.Tensor]


def load_state(path: Path) -> StateDict:
    if not path.exists():
        raise FileNotFoundError(f"Personalized client checkpoint not found: {path}")

    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]

    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")

    state: StateDict = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            state[key] = value.detach().cpu().clone()

    if not state:
        raise ValueError(f"No tensor state found in checkpoint: {path}")

    return state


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


def get_test_client_ids(sequence_file: str | Path) -> List[int]:
    # Use the processed client files as the authoritative client population.
    # The dataset itself reads the requested sequence file for train/test data.
    test_root = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "geolife"
        / "clients"
        / "test"
    )

    ids: List[int] = []
    for path in sorted(test_root.glob("user_*.csv")):
        try:
            ids.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue

    if not ids:
        raise RuntimeError(f"No test client files found in {test_root}")

    # Keep only clients for which the requested sequence file actually has
    # test samples. The dataset constructor is cheap and avoids assumptions
    # about the sequence-file client population.
    valid: List[int] = []
    for user_id in ids:
        dataset = GeoLifeClientDataset(
            user_id=user_id,
            mode="test",
            sequence_file=sequence_file,
        )
        if len(dataset) > 0:
            valid.append(user_id)

    return valid


def _forward(
    model: CPFPOIModel,
    batch: Tuple[torch.Tensor, ...],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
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

    return logits, targets


def evaluate_client(
    model: CPFPOIModel,
    user_id: int,
    sequence_file: str | Path,
    batch_size: int,
    device: torch.device,
) -> Tuple[dict, int, int]:
    test_dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="test",
        sequence_file=sequence_file,
    )

    train_dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
        sequence_file=sequence_file,
    )

    if len(test_dataset) == 0:
        raise ValueError(f"Client {user_id:03d} has no test samples.")

    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    total_samples = 0
    correct1 = 0
    correct5 = 0
    reciprocal_rank_sum = 0.0

    with torch.no_grad():
        for batch in loader:
            logits, targets = _forward(
                model=model,
                batch=batch,
                device=device,
            )

            total_loss += float(
                criterion(logits, targets).item()
            )
            total_samples += int(targets.numel())

            top1 = logits.argmax(dim=1)
            correct1 += int(
                (top1 == targets).sum().item()
            )

            top5 = torch.topk(
                logits,
                k=min(5, logits.size(1)),
                dim=1,
            ).indices
            correct5 += int(
                (top5 == targets.unsqueeze(1)).any(dim=1).sum().item()
            )

            # Full-ranking MRR:
            # rank = 1 + number of POIs with a strictly larger score.
            true_scores = logits.gather(
                1,
                targets.unsqueeze(1),
            ).squeeze(1)

            greater_count = (
                logits > true_scores.unsqueeze(1)
            ).sum(dim=1)

            ranks = greater_count.to(torch.float64) + 1.0
            reciprocal_rank_sum += float(
                (1.0 / ranks).sum().item()
            )

    result = {
        "user_id": user_id,
        "train_samples": len(train_dataset),
        "test_samples": total_samples,
        "loss": total_loss / total_samples,
        "acc1": correct1 / total_samples,
        "acc5": correct5 / total_samples,
        "mrr": reciprocal_rank_sum / total_samples,
    }

    return result, len(train_dataset), total_samples


def weighted_average(
    rows: List[dict],
    field: str,
) -> float:
    total = sum(row["test_samples"] for row in rows)
    if total == 0:
        return 0.0

    return sum(
        row[field] * row["test_samples"]
        for row in rows
    ) / total


def macro_average(
    rows: List[dict],
    field: str,
) -> float:
    if not rows:
        return 0.0

    return sum(row[field] for row in rows) / len(rows)


def train_bin(train_samples: int) -> str:
    if train_samples < 5:
        return "0-4"
    if train_samples < 20:
        return "5-19"
    if train_samples < 50:
        return "20-49"
    if train_samples < 100:
        return "50-99"
    return "100+"


def summarize_bin(rows: List[dict]) -> List[dict]:
    groups: dict[str, list[dict]] = {
        "0-4": [],
        "5-19": [],
        "20-49": [],
        "50-99": [],
        "100+": [],
    }

    for row in rows:
        groups[train_bin(row["train_samples"])].append(row)

    summary: List[dict] = []

    for name, members in groups.items():
        if not members:
            continue

        summary.append(
            {
                "train_bin": name,
                "clients": len(members),
                "test_samples": sum(
                    row["test_samples"] for row in members
                ),
                "mean_train_samples": sum(
                    row["train_samples"] for row in members
                ) / len(members),
                "micro_loss": weighted_average(members, "loss"),
                "micro_acc1": weighted_average(members, "acc1"),
                "micro_acc5": weighted_average(members, "acc5"),
                "micro_mrr": weighted_average(members, "mrr"),
                "macro_acc1": macro_average(members, "acc1"),
                "macro_acc5": macro_average(members, "acc5"),
                "macro_mrr": macro_average(members, "mrr"),
            }
        )

    return summary


def save_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "user_id",
        "train_samples",
        "test_samples",
        "loss",
        "acc1",
        "acc5",
        "mrr",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def save_bin_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate CPF-POI personalized client checkpoints on the "
            "corresponding client test data."
        )
    )

    parser.add_argument(
        "--checkpoint-root",
        default=str(DEFAULT_CHECKPOINT_ROOT),
        help="Folder containing user_XXX.pt personalized client states.",
    )

    parser.add_argument(
        "--sequence-file",
        default=str(DEFAULT_SEQUENCE_FILE),
        help="Sequence .npz file used for evaluation.",
    )

    parser.add_argument(
        "--label",
        default="distance_recovered_full_round15_personalized",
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
        help="0 = all valid clients; otherwise evaluate first N valid clients.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.clients < 0:
        raise ValueError("--clients must be >= 0")

    checkpoint_root = Path(args.checkpoint_root)
    if not checkpoint_root.is_absolute():
        checkpoint_root = PROJECT_ROOT / checkpoint_root
    checkpoint_root = checkpoint_root.resolve()

    sequence_file = Path(args.sequence_file)
    if not sequence_file.is_absolute():
        sequence_file = PROJECT_ROOT / sequence_file
    sequence_file = sequence_file.resolve()

    if not checkpoint_root.exists():
        raise FileNotFoundError(
            f"Checkpoint root not found: {checkpoint_root}"
        )

    if not sequence_file.exists():
        raise FileNotFoundError(
            f"Sequence file not found: {sequence_file}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    valid_client_ids = get_test_client_ids(sequence_file)

    if args.clients:
        valid_client_ids = valid_client_ids[: args.clients]

    if not valid_client_ids:
        raise RuntimeError(
            "No test clients with non-empty test datasets were found."
        )

    template = build_model()

    results: List[dict] = []

    print("=" * 78)
    print("CPF-POI Personalized Client Evaluation")
    print("=" * 78)
    print(f"Device: {device}")
    print(f"Sequence file: {sequence_file}")
    print(f"Checkpoint root: {checkpoint_root}")
    print(f"Clients: {len(valid_client_ids)}")
    print(f"Batch size: {args.batch_size}")
    print()

    for index, user_id in enumerate(
        valid_client_ids,
        start=1,
    ):
        checkpoint = checkpoint_root / f"user_{user_id:03d}.pt"

        if not checkpoint.exists():
            print(
                f"[{index:03d}/{len(valid_client_ids)}] "
                f"Client {user_id:03d} | MISSING CHECKPOINT | skip",
                flush=True,
            )
            continue

        state = load_state(checkpoint)

        model = CPFPOIModel(
            num_pois=template.representation.poi_embedding.num_embeddings,
            poi_coordinates=template.output.poi_coordinates.detach().cpu(),
            poi_embedding_dim=(
                template.representation.poi_embedding.embedding_dim
            ),
            time_embedding_dim=(
                template
                .representation
                .temporal_embedding
                .embedding
                .embedding_dim
            ),
            hidden_dim=template.representation.gru.gru.hidden_size,
            temporal_decay=template.temporal_spatial.beta,
            spatial_decay=template.temporal_spatial.eta,
        ).to(device)

        model.load_state_dict(state)
        model.eval()

        result, _, _ = evaluate_client(
            model=model,
            user_id=user_id,
            sequence_file=sequence_file,
            batch_size=args.batch_size,
            device=device,
        )

        results.append(result)

        print(
            f"[{index:03d}/{len(valid_client_ids)}] "
            f"Client {user_id:03d} | "
            f"train={result['train_samples']} | "
            f"test={result['test_samples']} | "
            f"Acc@1={result['acc1']:.6f} | "
            f"Acc@5={result['acc5']:.6f} | "
            f"MRR={result['mrr']:.6f}",
            flush=True,
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not results:
        raise RuntimeError(
            "No personalized client checkpoints were successfully evaluated."
        )

    total_test = sum(
        row["test_samples"] for row in results
    )

    micro_loss = weighted_average(results, "loss")
    micro_acc1 = weighted_average(results, "acc1")
    micro_acc5 = weighted_average(results, "acc5")
    micro_mrr = weighted_average(results, "mrr")

    macro_loss = macro_average(results, "loss")
    macro_acc1 = macro_average(results, "acc1")
    macro_acc5 = macro_average(results, "acc5")
    macro_mrr = macro_average(results, "mrr")

    bin_rows = summarize_bin(results)

    results_root = Path(
        PROJECT_ROOT / "results" / "cpf_poi"
    )
    client_csv = results_root / f"{args.label}_clients.csv"
    bins_csv = results_root / f"{args.label}_train_bins.csv"
    summary_txt = results_root / f"{args.label}_summary.txt"

    save_csv(client_csv, results)
    save_bin_csv(bins_csv, bin_rows)

    with summary_txt.open(
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(
            "CPF-POI Personalized Client Evaluation\n"
        )
        handle.write("=" * 70 + "\n")
        handle.write(f"Device: {device}\n")
        handle.write(f"Sequence file: {sequence_file}\n")
        handle.write(f"Checkpoint root: {checkpoint_root}\n")
        handle.write(f"Clients evaluated: {len(results)}\n")
        handle.write(f"Total test samples: {total_test}\n\n")

        handle.write("Micro average:\n")
        handle.write(f"Loss:   {micro_loss:.6f}\n")
        handle.write(f"Acc@1:  {micro_acc1:.6f}\n")
        handle.write(f"Acc@5:  {micro_acc5:.6f}\n")
        handle.write(f"MRR:    {micro_mrr:.6f}\n\n")

        handle.write("Macro average:\n")
        handle.write(f"Loss:   {macro_loss:.6f}\n")
        handle.write(f"Acc@1:  {macro_acc1:.6f}\n")
        handle.write(f"Acc@5:  {macro_acc5:.6f}\n")
        handle.write(f"MRR:    {macro_mrr:.6f}\n\n")

        handle.write("Performance by train-sample bin:\n")

        for row in bin_rows:
            handle.write(
                f"  {row['train_bin']:>5s} | "
                f"clients={row['clients']:3d} | "
                f"test={row['test_samples']:5d} | "
                f"mean_train={row['mean_train_samples']:.2f} | "
                f"micro Acc@1={row['micro_acc1']:.6f} | "
                f"micro Acc@5={row['micro_acc5']:.6f} | "
                f"micro MRR={row['micro_mrr']:.6f}\n"
            )

    print()
    print("=" * 78)
    print("Evaluation Summary")
    print("=" * 78)
    print(f"Clients evaluated: {len(results)}")
    print(f"Total test samples: {total_test}")
    print()
    print("Micro average:")
    print(f"Loss:   {micro_loss:.6f}")
    print(f"Acc@1:  {micro_acc1:.6f}")
    print(f"Acc@5:  {micro_acc5:.6f}")
    print(f"MRR:    {micro_mrr:.6f}")
    print()
    print("Macro average:")
    print(f"Loss:   {macro_loss:.6f}")
    print(f"Acc@1:  {macro_acc1:.6f}")
    print(f"Acc@5:  {macro_acc5:.6f}")
    print(f"MRR:    {macro_mrr:.6f}")
    print()
    print("Performance by train-sample bin:")
    for row in bin_rows:
        print(
            f"  {row['train_bin']:>5s} | "
            f"clients={row['clients']:3d} | "
            f"test={row['test_samples']:5d} | "
            f"micro Acc@1={row['micro_acc1']:.6f} | "
            f"micro Acc@5={row['micro_acc5']:.6f} | "
            f"micro MRR={row['micro_mrr']:.6f}"
        )

    print()
    print(f"Client results saved: {client_csv}")
    print(f"Train-bin results saved: {bins_csv}")
    print(f"Summary saved: {summary_txt}")


if __name__ == "__main__":
    main()
