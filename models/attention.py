from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAttention(nn.Module):
    """
    Attention for fusing POI and temporal representations.

    Input:
        [batch, sequence, num_features, embedding_dim]

    Output:
        [batch, sequence, embedding_dim]
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()

        self.w4 = nn.Linear(
            input_dim,
            1,
            bias=False,
        )

        self.activation = nn.Tanh()

    def forward(
        self,
        representations: torch.Tensor,
    ) -> torch.Tensor:

        # [B, S, F, D] -> [B, S, F, 1]
        scores = self.w4(
            representations
        )

        # nonlinear activation
        scores = self.activation(scores)

        # [B, S, F]
        scores = scores.squeeze(-1)

        # attention over feature dimension
        alpha = F.softmax(
            scores,
            dim=-1,
        )

        # weighted fusion
        fused = torch.sum(
            alpha.unsqueeze(-1)
            * representations,
            dim=-2,
        )

        return fused