from __future__ import annotations

import torch
import torch.nn as nn


class TemporalSpatialWeighting(nn.Module):
    """
    Temporal-spatial weighting from the CPF-POI model.

    Temporal part:
        exp(-beta * DeltaT)

    Spatial part:
        exp(-eta * DeltaS)

    where DeltaT is measured in days.

    The returned weights are normalized across the
    sequence before weighted fusion.
    """

    def __init__(
        self,
        beta: float = 0.1,
        eta: float = 1000.0,
    ) -> None:
        super().__init__()

        self.beta = beta
        self.eta = eta

    def forward(
        self,
        timestamps: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> torch.Tensor:

        if timestamps.ndim != 2:
            raise ValueError(
                "timestamps must have shape [batch, sequence]."
            )

        if coordinates.ndim != 3:
            raise ValueError(
                "coordinates must have shape [batch, sequence, 2]."
            )

        if timestamps.shape[:2] != coordinates.shape[:2]:
            raise ValueError(
                "timestamps and coordinates must have matching "
                "batch and sequence dimensions."
            )

        # Use float32 consistently.
        timestamps = timestamps.float()
        coordinates = coordinates.float()

        # Current / last record.
        current_timestamp = timestamps[:, -1:]
        current_coordinates = coordinates[:, -1:, :]

        # Real elapsed time in days.
        delta_t_days = torch.abs(
            current_timestamp - timestamps
        ) / 86400.0

        # Euclidean spatial distance.
        delta_s = torch.sqrt(
            torch.sum(
                (coordinates - current_coordinates) ** 2,
                dim=-1,
            )
        )

        # Temporal weighting.
        temporal_weight = torch.exp(
            -self.beta * delta_t_days
        )

        # Spatial weighting.
        spatial_weight = torch.exp(
            -self.eta * delta_s
        )

        # Combined temporal-spatial weighting.
        raw_weights = (
            temporal_weight * spatial_weight
        )

        # Normalize weights across the sequence.
        denominator = raw_weights.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-12)

        weights = raw_weights / denominator

        return weights


class TemporalSpatialFusion(nn.Module):
    """
    Weighted sum of GRU hidden states.

        v_seq = Sum(W_seq * v_tau)

    Input:
        hidden:
            [batch, sequence, hidden_dim]

        weights:
            [batch, sequence]

    Output:
        [batch, hidden_dim]
    """

    def forward(
        self,
        hidden: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:

        if hidden.ndim != 3:
            raise ValueError(
                "hidden must have shape [batch, sequence, hidden_dim]."
            )

        if weights.ndim != 2:
            raise ValueError(
                "weights must have shape [batch, sequence]."
            )

        if hidden.shape[:2] != weights.shape:
            raise ValueError(
                "hidden and weights must have matching "
                "batch and sequence dimensions."
            )

        return torch.sum(
            weights.unsqueeze(-1) * hidden,
            dim=1,
        )