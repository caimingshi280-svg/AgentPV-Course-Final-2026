"""Architecture factory for AgentPV classifiers.

Keeps ``training.train``, ``evaluation.pytorch_runner``, and ONNX export
on one dispatch table so a new ``model_arch`` string cannot drift.
"""
from __future__ import annotations

from torch import nn

from models.cnn1d import CNN1D
from models.lstm import LSTMClassifier
from models.transformer import TinyTransformer

SUPPORTED_ARCHS: tuple[str, ...] = ("CNN1D", "LSTM", "TinyTransformer")


def build_classifier(
    arch: str,
    *,
    in_channels: int,
    n_classes: int,
    dropout: float = 0.30,
) -> nn.Module:
    """Construct a :class:`models.base.BaseClassifier` by architecture name."""

    key = arch.strip()
    if key == "CNN1D":
        return CNN1D(in_channels=in_channels, n_classes=n_classes, dropout=dropout)
    if key == "LSTM":
        return LSTMClassifier(
            in_channels=in_channels, n_classes=n_classes, dropout=dropout
        )
    if key == "TinyTransformer":
        return TinyTransformer(
            in_channels=in_channels, n_classes=n_classes, dropout=dropout
        )
    raise ValueError(
        f"unsupported model_arch={arch!r}; expected one of {SUPPORTED_ARCHS}"
    )
