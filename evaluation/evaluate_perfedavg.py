from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
import datasets.geolife as geolife_data
from datasets.poi_encoder import POIEncoder
from evaluation.metrics import topk_metrics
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

CLIENT_TEST_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "geolife"
    / "clients"
    / "test"
)

CHECKPOINT_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "perfedavg"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "perfedavg"
)


def build_model() -> CPFPOIModel:
    """
    Build the same model architecture used during
    Per-FedAvg training.
    """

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


def get_test_client_ids() -> list[int]:
    """
    Get all clients that have a test split.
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
    Load Per-FedAvg checkpoint.

    Returns:
        checkpoint round number
    """

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{checkpoint_path}"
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

    return int(
        checkpoint.get("round", -1)
    )


def adapt_model(
    model: CPFPOIModel,
    user_id: int,
    device: torch.device,
    batch_size: int,
    adaptation_steps: int,
    adaptation_lr: float,
) -> float:
    """
    Adapt the Per-FedAvg initialization locally.

    This follows the first-order adaptation idea:
        theta' = theta - alpha * grad(L_local)

    Returns:
        average adaptation loss
    """

    train_dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
    )

    if len(train_dataset) == 0:
        raise ValueError(
            f"Client {user_id:03d} has no training samples."
        )

    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    criterion = nn.CrossEntropyLoss()

    model.train()

    iterator = iter(loader)

    total_loss = 0.0
    performed_steps = 0

    for _ in range(adaptation_steps):

        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        (
            poi_ids,
            time_ids,
            timestamps,
            coordinates,
            targets,
        ) = batch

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

        parameters = tuple(
            model.parameters()
        )

        gradients = torch.autograd.grad(
            loss,
            parameters,
            create_graph=False,
            allow_unused=True,
        )

        with torch.no_grad():

            for parameter, gradient in zip(
                parameters,
                gradients,
            ):

                if gradient is not None:
                    parameter.sub_(
                        adaptation_lr * gradient
                    )

        total_loss += loss.detach().item()
        performed_steps += 1

    if performed_steps == 0:
        raise RuntimeError(
            f"No adaptation step performed "
            f"for client {user_id:03d}."
        )

    return (
        total_loss / performed_steps
    )


@torch.no_grad()
def evaluate_client(
    model: CPFPOIModel,
    user_id: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, float | int]:

    test_dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="test",
    )

    if len(test_dataset) == 0:
        return {
            "user_id": user_id,
            "samples": 0,
            "loss": float("nan"),
            "acc_at_1": float("nan"),
            "acc_at_5": float("nan"),
            "mrr": float("nan"),
        }

    loader = DataLoader(
        test_dataset,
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
        "loss": (
            total_loss / total_samples
        ),
        "acc_at_1": (
            acc1_sum / total_samples
        ),
        "acc_at_5": (
            acc5_sum / total_samples
        ),
        "mrr": (
            mrr_sum / total_samples
        ),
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
            "No valid client test results."
        )

    total_samples = sum(
        int(result["samples"])
        for result in valid
    )

    # ---------------------------------------------------------
    # Micro average
    # ---------------------------------------------------------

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
    # Macro average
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
        description=(
            "Evaluate Per-FedAvg after "
            "local adaptation."
        )
    )

    parser.add_argument(
        "--round",
        type=int,
        default=10,
        help=(
            "Per-FedAvg checkpoint round "
            "to evaluate."
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Test/adaptation batch size.",
    )

    parser.add_argument(
        "--adaptation-steps",
        type=int,
        default=1,
        help=(
            "Number of local adaptation "
            "gradient steps per client."
        ),
    )

    parser.add_argument(
        "--adaptation-lr",
        type=float,
        default=1e-4,
        help=(
            "Local adaptation learning rate."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )


    parser.add_argument(
        "--checkpoint-root", type=Path, default=None,
        help="Override checkpoint directory for this experiment.",
    )
    parser.add_argument(
        "--result-root", type=Path, default=None,
        help="Override result directory for this experiment.",
    )
    parser.add_argument(
        "--sequence-file", type=Path, default=None,
        help="NPZ sequence file used by GeoLifeClientDataset.",
    )
    return parser.parse_args()


def main() -> None:

    args = parse_args()


    checkpoint_root = args.checkpoint_root or CHECKPOINT_ROOT
    result_root = args.result_root or RESULT_ROOT

    if args.sequence_file is not None:
        sequence_file = args.sequence_file.resolve()
        if not sequence_file.is_file():
            raise FileNotFoundError(f"Sequence file not found: {sequence_file}")
        os.environ["CPF_SEQUENCE_FILE"] = str(sequence_file)
        # The dataset class reads this module-level setting when constructing datasets.
        if hasattr(geolife_data, "SEQUENCE_FILE"):
            geolife_data.SEQUENCE_FILE = sequence_file
        print(f"Sequence file: {sequence_file}")
    if args.round <= 0:
        raise ValueError(
            "--round must be > 0."
        )

    if args.batch_size <= 0:
        raise ValueError(
            "--batch-size must be > 0."
        )

    if args.adaptation_steps <= 0:
        raise ValueError(
            "--adaptation-steps must be > 0."
        )

    if args.adaptation_lr <= 0:
        raise ValueError(
            "--adaptation-lr must be > 0."
        )

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint_path = checkpoint_root / f"round_{args.round:03d}.pt"

    print("=" * 70)
    print("Per-FedAvg Evaluation")
    print("=" * 70)

    print(f"Device: {device}")
    print(
        f"Checkpoint: {checkpoint_path}"
    )
    print(
        f"Batch size: {args.batch_size}"
    )
    print(
        f"Adaptation steps: "
        f"{args.adaptation_steps}"
    )
    print(
        f"Adaptation learning rate: "
        f"{args.adaptation_lr}"
    )

    # ---------------------------------------------------------
    # Load shared Per-FedAvg initialization
    # ---------------------------------------------------------

    base_model = build_model().to(device)

    checkpoint_round = load_checkpoint(
        model=base_model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print(
        f"Checkpoint round: {checkpoint_round}"
    )

    # Keep the checkpoint initialization fixed.
    base_state = {
        key: value.detach().cpu().clone()
        for key, value in base_model.state_dict().items()
    }

    # ---------------------------------------------------------
    # Clients
    # ---------------------------------------------------------

    client_ids = get_test_client_ids()

    if not client_ids:
        raise RuntimeError(
            f"No test clients found in:\n"
            f"{CLIENT_TEST_ROOT}"
        )

    print(
        f"Test client files: {len(client_ids)}"
    )

    results = []

    # ---------------------------------------------------------
    # Per-client adaptation + evaluation
    # ---------------------------------------------------------

    for index, user_id in enumerate(
        client_ids,
        start=1,
    ):

        # Create a completely independent local model.
        local_model = build_model().to(device)

        local_model.load_state_dict(
            base_state
        )

        train_dataset = GeoLifeClientDataset(
            user_id=user_id,
            mode="train",
        )

        test_dataset = GeoLifeClientDataset(
            user_id=user_id,
            mode="test",
        )

        if len(test_dataset) == 0:
            print(
                f"[{index:03d}/{len(client_ids):03d}] "
                f"Client {user_id:03d} | "
                f"NO TEST SAMPLES"
            )
            continue

        # -----------------------------------------------------
        # Local adaptation
        # -----------------------------------------------------

        adaptation_loss = adapt_model(
            model=local_model,
            user_id=user_id,
            device=device,
            batch_size=args.batch_size,
            adaptation_steps=args.adaptation_steps,
            adaptation_lr=args.adaptation_lr,
        )

        # -----------------------------------------------------
        # Test after adaptation
        # -----------------------------------------------------

        result = evaluate_client(
            model=local_model,
            user_id=user_id,
            device=device,
            batch_size=args.batch_size,
        )

        results.append(result)

        print(
            f"[{index:03d}/{len(client_ids):03d}] "
            f"Client {user_id:03d} | "
            f"train={len(train_dataset):,} | "
            f"test={int(result['samples']):,} | "
            f"adapt_loss={adaptation_loss:.6f} | "
            f"Acc@1={float(result['acc_at_1']):.6f} | "
            f"Acc@5={float(result['acc_at_5']):.6f} | "
            f"MRR={float(result['mrr']):.6f}"
        )

        # Explicitly delete the local copy before
        # moving to the next client.
        del local_model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    summary = summarize_results(
        results
    )

    print()
    print("=" * 70)
    print("Per-FedAvg Evaluation Summary")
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
        f"Loss:   "
        f"{float(summary['micro_loss']):.6f}"
    )
    print(
        f"Acc@1:  "
        f"{float(summary['micro_acc_at_1']):.6f}"
    )
    print(
        f"Acc@5:  "
        f"{float(summary['micro_acc_at_5']):.6f}"
    )
    print(
        f"MRR:    "
        f"{float(summary['micro_mrr']):.6f}"
    )

    print()
    print("Macro average:")
    print(
        f"Loss:   "
        f"{float(summary['macro_loss']):.6f}"
    )
    print(
        f"Acc@1:  "
        f"{float(summary['macro_acc_at_1']):.6f}"
    )
    print(
        f"Acc@5:  "
        f"{float(summary['macro_acc_at_5']):.6f}"
    )
    print(
        f"MRR:    "
        f"{float(summary['macro_mrr']):.6f}"
    )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------
    result_root.mkdir(parents=True, exist_ok=True)
    client_result_path = (
        result_root
        / f"round_{args.round:03d}_clients.csv"
    )

    save_client_results(
        results=results,
        path=client_result_path,
    )

    summary_path = (
        result_root
        / f"round_{args.round:03d}_summary.txt"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "Per-FedAvg Evaluation Summary\n"
        )

        file.write(
            "=" * 50 + "\n"
        )

        file.write(
            f"checkpoint_round: {checkpoint_round}\n"
        )

        file.write(
            f"adaptation_steps: "
            f"{args.adaptation_steps}\n"
        )

        file.write(
            f"adaptation_lr: "
            f"{args.adaptation_lr}\n"
        )

        for key, value in summary.items():
            file.write(
                f"{key}: {value}\n"
            )

    print()
    print(
        "Client results saved to:"
    )
    print(client_result_path)

    print()
    print(
        "Summary saved to:"
    )
    print(summary_path)

    print()
    print("=" * 70)
    print("Evaluation finished")
    print("=" * 70)


if __name__ == "__main__":
    main()