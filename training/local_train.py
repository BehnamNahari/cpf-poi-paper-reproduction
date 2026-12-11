from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.geolife import GeoLifeClientDataset
from datasets.poi_encoder import POIEncoder
from models.cpf_poi import CPFPOIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "local"


@dataclass
class TrainResult:
    best_epoch: int
    best_train_loss: float
    test_loss: float | None
    acc_at_1: float | None
    acc_at_5: float | None
    mrr: float | None


def compute_topk_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[float, float, float]:
    """Return Acc@1, Acc@5 and MRR."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, num_pois]")

    if targets.ndim != 1:
        raise ValueError("targets must have shape [batch]")

    batch_size = targets.size(0)
    max_k = min(5, logits.size(1))

    topk = torch.topk(logits, k=max_k, dim=1).indices

    top1_correct = (topk[:, 0] == targets).float().sum().item()
    top5_correct = (topk == targets.unsqueeze(1)).any(dim=1).float().sum().item()

    reciprocal_rank = torch.zeros(
        batch_size,
        dtype=torch.float32,
        device=targets.device,
    )

    matches = topk == targets.unsqueeze(1)
    rows, cols = torch.where(matches)
    reciprocal_rank[rows] = 1.0 / (cols.float() + 1.0)

    return (
        top1_correct / batch_size,
        top5_correct / batch_size,
        reciprocal_rank.sum().item() / batch_size,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()

    total_loss = 0.0
    total_samples = 0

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

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            poi_ids=poi_ids,
            time_ids=time_ids,
            timestamps=timestamps,
            coordinates=coordinates,
        )

        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training loader is empty.")

    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, float]:
    model.eval()

    if len(loader.dataset) == 0:
        raise ValueError("Evaluation dataset is empty.")

    total_loss = 0.0
    total_samples = 0
    top1_sum = 0.0
    top5_sum = 0.0
    mrr_sum = 0.0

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

        loss = criterion(logits, targets)

        acc1, acc5, mrr = compute_topk_metrics(
            logits,
            targets,
        )

        batch_size = targets.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        top1_sum += acc1 * batch_size
        top5_sum += acc5 * batch_size
        mrr_sum += mrr * batch_size

    return (
        total_loss / total_samples,
        top1_sum / total_samples,
        top5_sum / total_samples,
        mrr_sum / total_samples,
    )


def build_model() -> CPFPOIModel:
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


def train_client(
    user_id: int,
    epochs: int = 2,
    batch_size: int = 20,
    learning_rate: float = 1e-4,
    patience: int | None = None,
) -> TrainResult:
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="train",
    )

    test_dataset = GeoLifeClientDataset(
        user_id=user_id,
        mode="test",
    )

    if len(train_dataset) == 0:
        raise ValueError(f"User {user_id:03d} has no training samples.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    test_loader = None
    if len(test_dataset) > 0:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

    model = build_model().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.6f}"
        )

        # For the first local smoke test we select the best
        # model using training loss. Full FL validation/early
        # stopping policy is handled later.
        if train_loss < best_loss:
            best_loss = train_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1

        if patience is not None and stale_epochs >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss = None
    acc1 = None
    acc5 = None
    mrr = None

    if test_loader is not None:
        (
            test_loss,
            acc1,
            acc5,
            mrr,
        ) = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        print()
        print(
            f"Test | loss={test_loss:.6f} | "
            f"Acc@1={acc1:.6f} | "
            f"Acc@5={acc5:.6f} | "
            f"MRR={mrr:.6f}"
        )

    CHECKPOINT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        CHECKPOINT_ROOT
        / f"user_{user_id:03d}_local.pt"
    )

    torch.save(
        {
            "user_id": user_id,
            "model_state_dict": model.state_dict(),
            "best_epoch": best_epoch,
            "best_train_loss": best_loss,
        },
        checkpoint_path,
    )

    print()
    print("Checkpoint:")
    print(checkpoint_path)

    return TrainResult(
        best_epoch=best_epoch,
        best_train_loss=best_loss,
        test_loss=test_loss,
        acc_at_1=acc1,
        acc_at_5=acc5,
        mrr=mrr,
    )


def main() -> None:
    print("=" * 70)
    print("CPF-POI Local Training Test")
    print("=" * 70)

    user_id = 0

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device:", device)
    print("Client:", f"{user_id:03d}")

    result = train_client(
        user_id=user_id,
        epochs=2,
        batch_size=20,
        learning_rate=1e-4,
        patience=None,
    )

    print()
    print("=" * 70)
    print("Local training finished")
    print("=" * 70)
    print("Best epoch:", result.best_epoch)
    print("Best train loss:", f"{result.best_train_loss:.6f}")


if __name__ == "__main__":
    main()
