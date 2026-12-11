from __future__ import annotations

import torch
import torch.nn as nn

from models.representation import RepresentationExtractor
from models.temporal_spatial import (
    TemporalSpatialFusion,
    TemporalSpatialWeighting,
)
from models.output import OutputModule


class CPFPOIModel(nn.Module):
    """
    Local CPF-POI recommendation model.

    Pipeline:
        POI/time IDs
            -> representation extraction
            -> temporal-spatial weighting
            -> weighted fusion
            -> output layer + spatial preference
            -> POI logits

    This class implements the local recommendation model only.
    Location recovery and server-side adaptive clustering are added later.
    """

    def __init__(
        self,
        num_pois: int,
        poi_coordinates,
        poi_embedding_dim: int = 128,
        time_embedding_dim: int = 128,
        hidden_dim: int = 512,
        temporal_decay: float = 0.1,
        spatial_decay: float = 1000.0,
    ) -> None:
        super().__init__()

        self.representation = RepresentationExtractor(
            num_pois=num_pois,
            poi_embedding_dim=poi_embedding_dim,
            time_embedding_dim=time_embedding_dim,
            hidden_dim=hidden_dim,
        )

        self.temporal_spatial = TemporalSpatialWeighting(
            beta=temporal_decay,
            eta=spatial_decay,
        )

        self.fusion = TemporalSpatialFusion()

        self.output = OutputModule(
            num_pois=num_pois,
            hidden_dim=hidden_dim,
            poi_coordinates=poi_coordinates,
        )

    def forward(
        self,
        poi_ids: torch.Tensor,
        time_ids: torch.Tensor,
        timestamps: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            poi_ids:      [batch, sequence_length]
            time_ids:     [batch, sequence_length]
            timestamps:   [batch, sequence_length], seconds
            coordinates:  [batch, sequence_length, 2]

        Returns:
            logits: [batch, num_pois]
        """
        if poi_ids.ndim != 2:
            raise ValueError("poi_ids must have shape [batch, sequence_length]")

        if time_ids.ndim != 2:
            raise ValueError("time_ids must have shape [batch, sequence_length]")

        if timestamps.ndim != 2:
            raise ValueError("timestamps must have shape [batch, sequence_length]")

        if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
            raise ValueError(
                "coordinates must have shape [batch, sequence_length, 2]"
            )

        timestamps = timestamps.float()
        coordinates = coordinates.float()

        hidden = self.representation(
            poi_ids=poi_ids,
            time_ids=time_ids,
        )

        weights = self.temporal_spatial(
            timestamps=timestamps,
            coordinates=coordinates,
        )

        fused = self.fusion(
            hidden=hidden,
            weights=weights,
        )

        current_coordinates = coordinates[:, -1, :]

        logits = self.output(
            representation=fused,
            current_coordinates=current_coordinates,
        )

        return logits
