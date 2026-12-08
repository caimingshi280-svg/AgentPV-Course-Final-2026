"""One-layer LSTM classifier — Phase 2 diagnostic baseline (FP32 only).

Not used for INT8 ablations: recurrent graphs are outside the C1 claim
and are a poor match for the course ORT static pipeline.
"""
from __future__ import annotations

import torch
from torch import nn

from models.base import BaseClassifier


class LSTMClassifier(BaseClassifier):
    """Last-step LSTM head on ``(B, T, F)`` windows."""

    def __init__(
        self,
        in_channels: int = 8,
        n_classes: int = 7,
        hidden_size: int = 64,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected 3D input (B, T, F), got shape {tuple(x.shape)}")
        if x.shape[-1] != self.in_channels:
            raise ValueError(
                f"expected F={self.in_channels} feature channels, got F={x.shape[-1]}"
            )
        packed, _ = self.lstm(x)
        return self.head(packed[:, -1, :])
