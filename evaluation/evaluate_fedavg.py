from __future__ import annotations

import argparse
import csv
from pathlib import Path
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from evaluation.metrics import topk_metrics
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

CHECKPOINT_ROOT = Path(
    os.environ.get(
        "CPF_FEDAVG_CHECKPOINT_ROOT",
        str(PROJECT_ROOT / "checkpoints" / "fedavg"),
    )
)

RESULT_ROOT = Path(
    os.environ.get(
        "CPF_FEDAVG_RESULT_ROOT",
        str(PROJECT_ROOT / "results" / "fedavg"),
    )
)


def build_model() -> CPFPOIModel:
    """
    Build the exact same architecture used during FedAvg.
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


def get_test_client_ids() -> list[int]:
    """
    Return clients having a test split file.
    """

    if not CLIENT_TEST_ROOT.exists():
        raise RuntimeError(
            f"Test directory does not exist:\n"
            f"{CLIENT_TEST_ROOT}"
        )

    client_ids: list[int] = []

    for path in CLIENT_TEST_ROOT.glob("user_*.csv"):
        try:
            user_id = int(path.stem.split("_")[1])
            client_ids.append(user_id)
        except (IndexError, ValueError):
            continue

    return sorted(client_ids)


def load_checkpoint(
    model: CPFPOIModel,
    checkpoint_path: Path,
    device: torch.device,
) -> int:
    """
    Load a FedAvg checkpoint.

    Returns:
        federated round stored in checkpoint
    """

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            "Checkpoint does not contain "
            "'model_state_dict'."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return int(checkpoint.get("round", -1))


@torch.no_grad()
def evaluate_client(
    model: CPFPOIModel,
    user_id: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, float | int]:

    dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="test",
    )

    if len(dataset) == 0:
        return {
            "user_id": user_id,
            "samples": 0,
            "loss": float("nan"),
            "acc_at_1": float("nan"),
            "acc_at_5": float("nan"),
            "mrr": float("nan"),
        }

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0

    acc1_sum = 0.0
    acc5_sum = 0.0
    mrr_sum = 0.0

    model.eval()

    for (
        poi_ids,
        time_ids,
        timestamps,
        coordinates,
        targets,
    ) in loader:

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

        loss = criterion(
            logits,
            targets,
        )

        acc1, acc5, mrr = topk_metrics(
            logits,
            targets,
            k=5,
        )

        batch_samples = targets.size(0)

        total_loss += (
            loss.item() * batch_samples
        )

        acc1_sum += (
            acc1 * batch_samples
        )

        acc5_sum += (
            acc5 * batch_samples
        )

        mrr_sum += (
            mrr * batch_samples
        )

        total_samples += batch_samples

    return {
        "user_id": user_id,
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "acc_at_1": acc1_sum / total_samples,
        "acc_at_5": acc5_sum / total_samples,
        "mrr": mrr_sum / total_samples,
    }


def save_client_results(
    results: list[dict[str, float | int]],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "user_id",
        "samples",
        "loss",
        "acc_at_1",
        "acc_at_5",
        "mrr",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(results)


def summarize_results(
    results: list[dict[str, float | int]],
) -> dict[str, float | int]:

    valid = [
        result
        for result in results
        if int(result["samples"]) > 0
    ]

    if not valid:
        raise RuntimeError(
            "No client has test samples."
        )

    # ---------------------------------------------------------
    # Micro average:
    # each test sample has equal weight.
    # ---------------------------------------------------------

    total_samples = sum(
        int(result["samples"])
        for result in valid
    )

    micro_loss = sum(
        float(result["loss"])
        * int(result["samples"])
        for result in valid
    ) / total_samples

    micro_acc1 = sum(
        float(result["acc_at_1"])
        * int(result["samples"])
        for result in valid
    ) / total_samples

    micro_acc5 = sum(
        float(result["acc_at_5"])
        * int(result["samples"])
        for result in valid
    ) / total_samples

    micro_mrr = sum(
        float(result["mrr"])
        * int(result["samples"])
        for result in valid
    ) / total_samples

    # ---------------------------------------------------------
    # Macro average:
    # each client has equal weight.
    # Useful for client-level analysis / CDF.
    # ---------------------------------------------------------

    macro_loss = sum(
        float(result["loss"])
        for result in valid
    ) / len(valid)

    macro_acc1 = sum(
        float(result["acc_at_1"])
        for result in valid
    ) / len(valid)

    macro_acc5 = sum(
        float(result["acc_at_5"])
        for result in valid
    ) / len(valid)

    macro_mrr = sum(
        float(result["mrr"])
        for result in valid
    ) / len(valid)

    return {
        "clients_evaluated": len(valid),
        "total_test_samples": total_samples,

        "micro_loss": micro_loss,
        "micro_acc_at_1": micro_acc1,
        "micro_acc_at_5": micro_acc5,
        "micro_mrr": micro_mrr,

        "macro_loss": macro_loss,
        "macro_acc_at_1": macro_acc1,
        "macro_acc_at_5": macro_acc5,
        "macro_mrr": macro_mrr,
    }


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Evaluate FedAvg checkpoint on GeoLife test clients."
    )

    parser.add_argument(
        "--round",
        type=int,
        default=10,
        help="FedAvg checkpoint round to evaluate.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Evaluation batch size.",
    )

    return parser.parse_args()


def main() -> None:

    args = parse_args()

    if args.round <= 0:
        raise ValueError("--round must be > 0.")

    if args.batch_size <= 0:
        raise ValueError(
            "--batch-size must be > 0."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint_path = (
        CHECKPOINT_ROOT
        / f"round_{args.round:03d}.pt"
    )

    print("=" * 70)
    print("FedAvg Evaluation")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Batch size: {args.batch_size}")

    # ---------------------------------------------------------
    # Build model
    # ---------------------------------------------------------

    model = build_model().to(device)

    checkpoint_round = load_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print(
        f"Checkpoint round: {checkpoint_round}"
    )

    # ---------------------------------------------------------
    # Test clients
    # ---------------------------------------------------------

    client_ids = get_test_client_ids()

    if not client_ids:
        raise RuntimeError(
            f"No test client files found in:\n"
            f"{CLIENT_TEST_ROOT}"
        )

    print(
        f"Test client files: {len(client_ids)}"
    )

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    results = []

    for index, user_id in enumerate(
        client_ids,
        start=1,
    ):

        result = evaluate_client(
            model=model,
            user_id=user_id,
            device=device,
            batch_size=args.batch_size,
        )

        if int(result["samples"]) == 0:
            print(
                f"[{index:03d}/{len(client_ids):03d}] "
                f"Client {user_id:03d} | "
                f"NO TEST SAMPLES"
            )
            continue

        results.append(result)

        print(
            f"[{index:03d}/{len(client_ids):03d}] "
            f"Client {user_id:03d} | "
            f"samples={int(result['samples']):,} | "
            f"Acc@1={float(result['acc_at_1']):.6f} | "
            f"Acc@5={float(result['acc_at_5']):.6f} | "
            f"MRR={float(result['mrr']):.6f}"
        )

    # ---------------------------------------------------------
    # Aggregate metrics
    # ---------------------------------------------------------

    summary = summarize_results(results)

    print()
    print("=" * 70)
    print("Evaluation Summary")
    print("=" * 70)

    print(
        f"Clients evaluated: "
        f"{int(summary['clients_evaluated'])}"
    )

    print(
        f"Total test samples: "
        f"{int(summary['total_test_samples']):,}"
    )

    print()
    print("Micro average:")
    print(
        f"Loss:   {float(summary['micro_loss']):.6f}"
    )
    print(
        f"Acc@1:  {float(summary['micro_acc_at_1']):.6f}"
    )
    print(
        f"Acc@5:  {float(summary['micro_acc_at_5']):.6f}"
    )
    print(
        f"MRR:    {float(summary['micro_mrr']):.6f}"
    )

    print()
    print("Macro average:")
    print(
        f"Loss:   {float(summary['macro_loss']):.6f}"
    )
    print(
        f"Acc@1:  {float(summary['macro_acc_at_1']):.6f}"
    )
    print(
        f"Acc@5:  {float(summary['macro_acc_at_5']):.6f}"
    )
    print(
        f"MRR:    {float(summary['macro_mrr']):.6f}"
    )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    client_result_path = (
        RESULT_ROOT
        / f"round_{args.round:03d}_clients.csv"
    )

    save_client_results(
        results=results,
        path=client_result_path,
    )

    summary_path = (
        RESULT_ROOT
        / f"round_{args.round:03d}_summary.txt"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "FedAvg Evaluation Summary\n"
        )

        file.write(
            "=" * 50 + "\n"
        )

        for key, value in summary.items():
            file.write(
                f"{key}: {value}\n"
            )

    print()
    print(
        f"Client results saved to:\n"
        f"{client_result_path}"
    )

    print(
        f"Summary saved to:\n"
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()