from __future__ import annotations

import torch
import torch.nn as nn


class POIGRU(nn.Module):
    """
    GRU used to model sequential mobility patterns.

    Input:
        [batch, sequence, input_dim]

    Output:
        [batch, sequence, hidden_dim]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        output, _ = self.gru(x)

        return output