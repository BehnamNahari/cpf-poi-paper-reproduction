from __future__ import annotations

import torch
import torch.nn as nn

from models.embeddings import (
    POIEmbedding,
    TemporalEmbedding,
)

from models.attention import FeatureAttention

from models.gru import POIGRU


class RepresentationExtractor(nn.Module):
    """
    Complete representation extraction module.

    Pipeline:

        POI IDs
            +
        Time IDs
            ↓
        Embeddings
            ↓
        Attention
            ↓
        GRU
            ↓
        Hidden representations
    """

    def __init__(
        self,
        num_pois: int,
        poi_embedding_dim: int = 128,
        time_embedding_dim: int = 128,
        hidden_dim: int = 512,
    ) -> None:

        super().__init__()

        # Both representations must have
        # the same dimension before attention.
        if poi_embedding_dim != time_embedding_dim:
            raise ValueError(
                "POI and time embedding dimensions "
                "must be equal."
            )

        embedding_dim = poi_embedding_dim

        self.poi_embedding = POIEmbedding(
            num_pois=num_pois,
            embedding_dim=embedding_dim,
        )

        self.temporal_embedding = TemporalEmbedding(
            num_time_slots=168,
            embedding_dim=embedding_dim,
        )

        self.attention = FeatureAttention(
            input_dim=embedding_dim,
        )

        self.gru = POIGRU(
            input_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )

    def forward(
        self,
        poi_ids: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:

        # --------------------------------
        # POI representation
        # --------------------------------

        poi_repr = self.poi_embedding(
            poi_ids
        )

        # [B, S, D]

        # --------------------------------
        # Temporal representation
        # --------------------------------

        time_repr = self.temporal_embedding(
            time_ids
        )

        # [B, S, D]

        # --------------------------------
        # Stack features
        # --------------------------------

        representations = torch.stack(
            [
                poi_repr,
                time_repr,
            ],
            dim=2,
        )

        # [B, S, 2, D]

        # --------------------------------
        # Attention fusion
        # --------------------------------

        fused = self.attention(
            representations
        )

        # [B, S, D]

        # --------------------------------
        # GRU
        # --------------------------------

        hidden = self.gru(
            fused
        )

        # [B, S, 512]

        return hidden