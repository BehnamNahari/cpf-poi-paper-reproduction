from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class OutputModule(nn.Module):
    """
    CPF-POI output module.

    The model first maps the fused trajectory representation
    to one logit per POI:

        l_hat = v_seq W5 + b5 + b_s

    The spatial preference bias is represented here as
    negative Euclidean distance so that a nearer candidate
    receives a less negative spatial penalty.
    """

    def __init__(
        self,
        num_pois: int,
        hidden_dim: int,
        poi_coordinates: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()

        self.fc = nn.Linear(
            hidden_dim,
            num_pois,
        )

        coordinates = torch.as_tensor(
            poi_coordinates,
            dtype=torch.float32,
        )

        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(
                "poi_coordinates must have shape "
                "[num_pois, 2]."
            )

        if coordinates.shape[0] != num_pois:
            raise ValueError(
                "Number of POI coordinates must equal "
                "num_pois."
            )

        self.register_buffer(
            "poi_coordinates",
            coordinates,
        )

    def forward(
        self,
        representation: torch.Tensor,
        current_coordinates: torch.Tensor,
    ) -> torch.Tensor:

        if representation.ndim != 2:
            raise ValueError(
                "representation must have shape "
                "[batch, hidden_dim]."
            )

        if current_coordinates.ndim != 2:
            raise ValueError(
                "current_coordinates must have shape "
                "[batch, 2]."
            )

        logits = self.fc(
            representation
        )

        spatial_distance = torch.cdist(
            current_coordinates.float(),
            self.poi_coordinates,
            p=2,
        )

        spatial_bias = -spatial_distance

        return logits + spatial_bias
