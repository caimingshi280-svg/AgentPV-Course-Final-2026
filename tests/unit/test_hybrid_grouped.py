"""Unit tests for grouped-hybrid INT8 helpers (no full Hard run)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from models.factory import build_classifier
from models.lstm import LSTMClassifier
from models.transformer import TinyTransformer
from quantization.hybrid_grouped import (
    apply_grouped_quant,
    apply_window_offset,
    calibrate_grouped_scales,
    entropy_scale,
    fake_quant_numpy,
    load_hybrid_groups,
    minmax_scale,
)


def test_hybrid_groups_lock_loads() -> None:
    groups = load_hybrid_groups()
    assert groups.protocol_id == "agentpv-hybrid-v1"
    assert len(groups.sha256) == 64
    names = groups.feature_names("bess")
    assert names[4] == "R_est"
    sens = set(groups.sensitive_idx("bess"))
    std = set(groups.standard_idx("bess"))
    assert sens.isdisjoint(std)
    assert sens | std == set(range(8))


def test_minmax_scale_matches_absmax() -> None:
    x = np.array([-4.0, 2.0], dtype=np.float32)
    assert minmax_scale(x) == pytest.approx(4.0 / 127.0)


def test_entropy_scale_clips_or_equals_minmax() -> None:
    rng = np.random.default_rng(0)
    # Heavy-tailed: a few outliers, mass near 0 — entropy should clip.
    body = rng.normal(0.0, 0.3, size=8000)
    outliers = np.array([20.0, -18.0])
    x = np.concatenate([body, outliers])
    e = entropy_scale(x)
    m = minmax_scale(x)
    assert e > 0
    assert e <= m + 1e-9


def test_window_offset_zeroes_channel_mean() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 60, 8)).astype(np.float32)
    x[:, :, 2] += 3.0  # SOC-like DC
    residual, mu = apply_window_offset(x, (2,))
    np.testing.assert_allclose(residual[:, :, 2].mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(residual + mu, x, atol=1e-5)


def test_grouped_quant_is_deterministic_and_finite() -> None:
    groups = load_hybrid_groups()
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 60, 8)).astype(np.float32)
    g = calibrate_grouped_scales(x, groups, "bess")
    q1 = apply_grouped_quant(x, g)
    q2 = apply_grouped_quant(x, g)
    np.testing.assert_array_equal(q1, q2)
    assert np.isfinite(q1).all()
    # Standard channels share one scale.
    std_idx = groups.standard_idx("bess")
    assert len({round(float(g.scale[i]), 8) for i in std_idx}) == 1
    # Sensitive channels get their own scales (not all equal).
    sens_idx = groups.sensitive_idx("bess")
    assert len({round(float(g.scale[i]), 8) for i in sens_idx}) >= 2


def test_fake_quant_numpy_levels() -> None:
    x = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    q = fake_quant_numpy(x, 1.0 / 127.0)
    n_unique = len(np.unique(np.round(q * 127.0)))
    assert n_unique <= 255


def test_lstm_and_transformer_shapes() -> None:
    x = torch.randn(3, 60, 8)
    lstm = LSTMClassifier(in_channels=8, n_classes=5).eval()
    tr = TinyTransformer(in_channels=8, n_classes=5).eval()
    assert lstm(x).shape == (3, 5)
    assert tr(x).shape == (3, 5)
    cnn = build_classifier("CNN1D", in_channels=8, n_classes=5, dropout=0.0)
    assert cnn(x).shape == (3, 5)
    with pytest.raises(ValueError, match="unsupported model_arch"):
        build_classifier("MysteryModel", in_channels=8, n_classes=5, dropout=0.0)
