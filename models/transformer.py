"""Tiny Transformer encoder — Phase 2 diagnostic baseline (FP32 only).

One layer, ``d_model=32``, four heads. Intentionally smaller than the
CNN-1D so it is an honest lightweight baseline, not a capacity cheat.
"""
from __future__ import annotations

import torch
from torch import nn

from models.base import BaseClassifier


class TinyTransformer(BaseClassifier):
    """Mean-pooled Transformer encoder on ``(B, T, F)`` windows."""

    def __init__(
        self,
        in_channels: int = 8,
        n_classes: int = 7,
        d_model: int = 32,
        nhead: int = 4,
        n_layers: int = 1,
        dropout: float = 0.30,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_classes)
        nn.init.normal_(self.pos, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected 3D input (B, T, F), got shape {tuple(x.shape)}")
        if x.shape[-1] != self.in_channels:
            raise ValueError(
                f"expected F={self.in_channels} feature channels, got F={x.shape[-1]}"
            )
        t = x.shape[1]
        if t > self.pos.shape[1]:
            raise ValueError(f"sequence length {t} exceeds max_len={self.pos.shape[1]}")
        h = self.input_proj(x) + self.pos[:, :t, :]
        h = self.encoder(h)
        return self.head(h.mean(dim=1))
