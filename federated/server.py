from __future__ import annotations

from pathlib import Path

import torch

from federated.client import ClientUpdate
from federated.fedavg import fedavg


def aggregate_client_updates(
    global_model: torch.nn.Module,
    updates: list[ClientUpdate],
) -> torch.nn.Module:
    new_state = fedavg(updates)
    global_model.load_state_dict(new_state)
    return global_model


def save_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    round_number: int,
    client_ids: list[int],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "round": round_number,
            "client_ids": client_ids,
            "model_state_dict": model.state_dict(),
        },
        path,
    )
