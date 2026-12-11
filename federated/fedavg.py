from __future__ import annotations

from collections.abc import Iterable

import torch

from federated.client import ClientUpdate


def fedavg(updates: Iterable[ClientUpdate]) -> dict[str, torch.Tensor]:
    updates = list(updates)
    if not updates:
        raise ValueError("FedAvg requires at least one client update.")

    total_samples = sum(update.num_samples for update in updates)
    if total_samples <= 0:
        raise ValueError("Total number of client samples must be positive.")

    reference = updates[0].state_dict
    aggregated: dict[str, torch.Tensor] = {}

    for key, reference_value in reference.items():
        if torch.is_floating_point(reference_value) or torch.is_complex(reference_value):
            value = torch.zeros_like(reference_value)
            for update in updates:
                if key not in update.state_dict:
                    raise KeyError(f"Missing parameter '{key}' in client {update.user_id:03d}.")
                if update.state_dict[key].shape != reference_value.shape:
                    raise ValueError(f"Shape mismatch for '{key}'.")
                weight = update.num_samples / total_samples
                value.add_(update.state_dict[key], alpha=weight)
            aggregated[key] = value
        else:
            # Non-floating buffers are identical architecture metadata.
            aggregated[key] = reference_value.clone()

    return aggregated
