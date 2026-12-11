from __future__ import annotations

import torch
import torch.nn as nn


class POIEmbedding(nn.Module):
    def __init__(
        self,
        num_pois: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()

        self.num_embeddings = num_pois
        self.embedding_dim = embedding_dim

        self.embedding = nn.Embedding(
            num_embeddings=num_pois,
            embedding_dim=embedding_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x)


class TemporalEmbedding(nn.Module):
    """
    Embeds hour-of-week values.

    GeoLife uses:
        7 days × 24 hours = 168 temporal categories
    """

    def __init__(
        self,
        num_time_slots: int = 168,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=num_time_slots,
            embedding_dim=embedding_dim,
        )

    def forward(
        self,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:

        return self.embedding(time_ids)