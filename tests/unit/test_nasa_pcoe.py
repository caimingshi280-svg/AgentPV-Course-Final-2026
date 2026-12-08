"""Unit tests for NASA PCoE transfer helpers (no full training)."""
from __future__ import annotations

import numpy as np
import pytest

from evaluation.nasa_pcoe import (
    assign_label,
    calibrate_static_scales,
    load_nasa_protocol,
    resample_to_unit_grid,
)


def test_nasa_protocol_lock_loads() -> None:
    proto = load_nasa_protocol()
    assert proto.protocol_id == "agentpv-nasa-transfer-v1"
    assert len(proto.sha256) == 64
    assert proto.cells == ("B0005", "B0006", "B0007", "B0018")
    assert proto.feature_names() == ("V", "I", "T", "SoH", "Re")
    assert proto.window_size == 60
    assert proto.soh_fade_threshold == pytest.approx(0.90)
    assert proto.re_rise_ratio == pytest.approx(1.20)
    assert set(proto.sensitive_idx()) | set(proto.standard_idx()) == set(range(5))
    assert set(proto.sensitive_idx()).isdisjoint(proto.standard_idx())


def test_label_priority_resistance_over_fade() -> None:
    # Both flags fire → resistance_rise wins.
    assert (
        assign_label(soh=0.80, re_ratio=1.30, soh_fade_threshold=0.90, re_rise_ratio=1.20)
        == "resistance_rise"
    )
    assert (
        assign_label(soh=0.80, re_ratio=1.10, soh_fade_threshold=0.90, re_rise_ratio=1.20)
        == "capacity_fade"
    )
    assert (
        assign_label(soh=0.95, re_ratio=1.05, soh_fade_threshold=0.90, re_rise_ratio=1.20)
        == "normal_early"
    )


def test_resample_is_endpoints_preserving() -> None:
    t = np.array([0.0, 10.0, 20.0])
    y = np.array([1.0, 2.0, 3.0])
    out = resample_to_unit_grid(t, y, 5)
    assert out.shape == (5,)
    assert out[0] == pytest.approx(1.0)
    assert out[-1] == pytest.approx(3.0)


def test_static_scales_are_shared() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 60, 5)).astype(np.float32)
    x[:, :, 4] *= 0.01  # Re-like narrow channel
    g = calibrate_static_scales(x)
    assert len(set(round(float(s), 8) for s in g.scale)) == 1
    assert g.offset_idx == ()
