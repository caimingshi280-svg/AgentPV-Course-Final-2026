"""Channel-grouped hybrid INT8 PTQ (C1 method).

Scientific lock: ``configs/hybrid_groups.yaml``. The *only* difference
versus static per-tensor PTQ is how the 8 named input channels share
INT8 bins after z-score:

* wide-dynamic group → one shared MinMax scale;
* narrow-dynamic group → per-channel Entropy/KL scale;
* optional per-window mean offset on slow DC channels so bins are
  spent on the residual, not the DC level.

Weights and hidden activations still use per-tensor MinMax INT8 so the
ablation does not secretly give hybrid a weaker quantizer on the CNN.
Logits stay FP32.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F  # noqa: N812

from api.schemas import SystemType
from models.factory import build_classifier
from training.data import FeatureStats
from utils.paths import CONFIGS_DIR

DEFAULT_GROUPS_PATH: Path = CONFIGS_DIR / "hybrid_groups.yaml"
QMAX: float = 127.0
_EPS: float = 1e-12


@dataclass(frozen=True)
class HybridGroups:
    """Frozen channel-group protocol."""

    path: Path
    raw: dict[str, Any]
    sha256: str

    @property
    def protocol_id(self) -> str:
        return str(self.raw["protocol_id"])

    @property
    def n_bits(self) -> int:
        return int(self.raw.get("n_bits", 8))

    def system_block(self, system: str) -> dict[str, Any]:
        key = system.lower()
        if key not in self.raw:
            raise KeyError(f"hybrid groups missing system {key!r}")
        block = self.raw[key]
        if not isinstance(block, dict):
            raise TypeError(f"hybrid groups[{key}] must be a mapping")
        return block

    def feature_names(self, system: str) -> tuple[str, ...]:
        return tuple(str(n) for n in self.system_block(system)["feature_names"])

    def sensitive_idx(self, system: str) -> tuple[int, ...]:
        names = self.feature_names(system)
        return tuple(names.index(n) for n in self.system_block(system)["sensitive"])

    def standard_idx(self, system: str) -> tuple[int, ...]:
        names = self.feature_names(system)
        return tuple(names.index(n) for n in self.system_block(system)["standard"])

    def offset_idx(self, system: str) -> tuple[int, ...]:
        names = self.feature_names(system)
        return tuple(
            names.index(n) for n in self.system_block(system).get("offset_channels", [])
        )


def load_hybrid_groups(path: Path | None = None) -> HybridGroups:
    """Read and hash the grouping YAML (byte-for-byte, like Hard)."""

    import hashlib

    proto_path = (path or DEFAULT_GROUPS_PATH).resolve()
    text = proto_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"hybrid groups must be a mapping: {proto_path}")
    required = ("protocol_id", "bess", "pv", "sensitive_calib", "standard_calib")
    missing = [k for k in required if k not in raw]
    if missing:
        raise KeyError(f"hybrid groups missing keys {missing}: {proto_path}")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return HybridGroups(path=proto_path, raw=raw, sha256=digest)


# ---------------------------------------------------------------------------
# Scale calibration
# ---------------------------------------------------------------------------


def minmax_scale(arr: np.ndarray, qmax: float = QMAX) -> float:
    """Symmetric INT8 scale: max(|x|) / qmax."""

    if arr.size == 0:
        return _EPS
    amax = float(np.max(np.abs(np.asarray(arr, dtype=np.float64))))
    return max(amax / qmax, _EPS)


def _kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    mask = p > 0
    return float(np.sum(p[mask] * np.log((p[mask] + eps) / (q[mask] + eps))))


def _expand_quantized_hist(p: np.ndarray, n_levels: int) -> np.ndarray:
    """Collapse ``p`` into ``n_levels`` bins and expand uniformly back."""

    n = int(p.size)
    edges = np.linspace(0, n, n_levels + 1)
    coarse = np.zeros(n_levels, dtype=np.float64)
    for k in range(n_levels):
        lo = int(np.floor(edges[k]))
        hi = max(int(np.floor(edges[k + 1])), lo + 1)
        coarse[k] = p[lo:hi].sum()
    q = np.zeros(n, dtype=np.float64)
    for k in range(n_levels):
        lo = int(np.floor(edges[k]))
        hi = max(int(np.floor(edges[k + 1])), lo + 1)
        width = hi - lo
        if coarse[k] > 0 and width > 0:
            q[lo:hi] = coarse[k] / width
    return q


def entropy_scale(arr: np.ndarray, qmax: int = 127, nbins: int = 1024) -> float:
    """TensorRT-style KL clip on |x|, returned as a symmetric INT8 scale.

    Searches a clip threshold in ``(0, amax]`` that minimises KL(P || Q)
    between the original absolute histogram and its 128-level quantised
    counterpart. Falls back to MinMax if the histogram is degenerate.
    """

    flat = np.asarray(arr, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return _EPS
    amax = float(np.max(np.abs(flat)))
    if amax < _EPS:
        return _EPS
    hist, _ = np.histogram(np.abs(flat), bins=nbins, range=(0.0, amax))
    hist = hist.astype(np.float64)
    if hist.sum() <= 0:
        return minmax_scale(arr, qmax=float(qmax))
    best_kl = np.inf
    best_i = nbins - 1
    min_i = int(qmax)
    n_levels = int(qmax)
    for i in range(min_i, nbins):
        p = hist[: i + 1].copy()
        p[-1] += hist[i + 1 :].sum()
        if p.sum() <= 0:
            continue
        q = _expand_quantized_hist(p, n_levels)
        kl = _kl(p, q)
        if kl < best_kl:
            best_kl = kl
            best_i = i
    clip = amax * float(best_i + 1) / float(nbins)
    return max(clip / float(qmax), _EPS)


def fake_quant_numpy(x: np.ndarray, scale: np.ndarray | float) -> np.ndarray:
    """Symmetric fake-quant: clip(round(x/s), ±127) * s."""

    s = np.maximum(np.asarray(scale, dtype=np.float32), _EPS)
    q = np.clip(np.round(x / s), -QMAX, QMAX)
    return (q * s).astype(np.float32, copy=False)


def apply_window_offset(
    x: np.ndarray, offset_idx: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract per-window mean on selected channels. Returns (residual, mu)."""

    out = np.array(x, dtype=np.float32, copy=True)
    mu = np.zeros_like(out)
    if not offset_idx:
        return out, mu
    for idx in offset_idx:
        m = x[:, :, idx].mean(axis=1, keepdims=True).astype(np.float32)
        mu[:, :, idx] = m
        out[:, :, idx] = x[:, :, idx] - m
    return out, mu


@dataclass(frozen=True)
class GroupedScales:
    """Per-feature INT8 scales, length F. Standard channels share one value."""

    scale: np.ndarray  # (F,)
    offset_idx: tuple[int, ...]
    sensitive_idx: tuple[int, ...]
    standard_idx: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": [float(v) for v in self.scale.tolist()],
            "offset_idx": list(self.offset_idx),
            "sensitive_idx": list(self.sensitive_idx),
            "standard_idx": list(self.standard_idx),
        }


def calibrate_grouped_scales(
    x_std: np.ndarray,
    groups: HybridGroups,
    system: str,
) -> GroupedScales:
    """Fit input scales on *already standardised* calibration windows."""

    if x_std.ndim != 3:
        raise ValueError(f"expected (N, T, F), got {x_std.shape}")
    n_feat = x_std.shape[-1]
    names = groups.feature_names(system)
    if n_feat != len(names):
        raise ValueError(f"F={n_feat} != len(feature_names)={len(names)}")

    residual, _ = apply_window_offset(x_std, groups.offset_idx(system))
    scales = np.zeros(n_feat, dtype=np.float32)

    std_idx = groups.standard_idx(system)
    if std_idx:
        shared = minmax_scale(residual[:, :, list(std_idx)])
        for i in std_idx:
            scales[i] = shared

    sens_idx = groups.sensitive_idx(system)
    calib = str(groups.raw.get("sensitive_calib", "entropy")).lower()
    for i in sens_idx:
        channel = residual[:, :, i]
        scales[i] = (
            entropy_scale(channel) if calib == "entropy" else minmax_scale(channel)
        )

    return GroupedScales(
        scale=scales,
        offset_idx=groups.offset_idx(system),
        sensitive_idx=sens_idx,
        standard_idx=std_idx,
    )


def apply_grouped_quant(x_std: np.ndarray, grouped: GroupedScales) -> np.ndarray:
    """Window-offset → fake-quant → add DC back. ``x_std`` is (N, T, F)."""

    residual, mu = apply_window_offset(x_std, grouped.offset_idx)
    # Broadcast (F,) scales across (N, T, F).
    q = fake_quant_numpy(residual, grouped.scale.reshape(1, 1, -1))
    return q + mu


# ---------------------------------------------------------------------------
# Weight / activation PTQ around CNN-1D
# ---------------------------------------------------------------------------


def _minmax_tensor_scale(t: torch.Tensor) -> torch.Tensor:
    amax = t.detach().abs().max().clamp_min(_EPS)
    return amax / QMAX


def fake_quant_torch(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale.clamp_min(_EPS)
    return torch.clamp(torch.round(t / s), -QMAX, QMAX) * s


def _iter_quant_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    out: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear)):
            out.append((name, mod))
    return out


def collect_weight_scales(model: nn.Module) -> dict[str, torch.Tensor]:
    scales: dict[str, torch.Tensor] = {}
    for name, mod in _iter_quant_modules(model):
        scales[name] = _minmax_tensor_scale(mod.weight.data)
    return scales


def collect_activation_scales(
    model: nn.Module,
    x_std_q: torch.Tensor,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    """MinMax of Conv/Linear *outputs* on grouped-quantised calibration data."""

    model.eval()
    ranges: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks: list[Any] = []

    def _hook(name: str):
        def fn(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            y = out.detach()
            lo = y.amin()
            hi = y.amax()
            if name in ranges:
                lo = torch.minimum(ranges[name][0], lo)
                hi = torch.maximum(ranges[name][1], hi)
            ranges[name] = (lo, hi)

        return fn

    for name, mod in _iter_quant_modules(model):
        hooks.append(mod.register_forward_hook(_hook(name)))

    with torch.inference_mode():
        for start in range(0, int(x_std_q.shape[0]), batch_size):
            model(x_std_q[start : start + batch_size])
    for h in hooks:
        h.remove()

    scales: dict[str, torch.Tensor] = {}
    for name, (lo, hi) in ranges.items():
        amax = torch.maximum(lo.abs(), hi.abs()).clamp_min(_EPS)
        scales[name] = amax / QMAX
    return scales


def packed_int8_nbytes(model: nn.Module, n_input_scales: int) -> int:
    """Deployed-size proxy: INT8 weights + FP32 scales (no optimizer state)."""

    n_w = 0
    n_scale = n_input_scales
    for _, mod in _iter_quant_modules(model):
        n_w += int(mod.weight.numel())
        if mod.bias is not None:
            n_w += int(mod.bias.numel())  # keep bias FP32 in a real pack; count INT8-ish
        n_scale += 1  # weight scale
        n_scale += 1  # activation scale
    return n_w + n_scale * 4


class GroupedHybridPredictor:
    """Predictor: raw window → z-score → grouped input INT8 → CNN PTQ."""

    def __init__(
        self,
        checkpoint_path: Path,
        groups: HybridGroups,
        grouped: GroupedScales,
        *,
        device: str = "cpu",
        weight_scales: dict[str, torch.Tensor] | None = None,
        act_scales: dict[str, torch.Tensor] | None = None,
    ) -> None:
        payload = torch.load(
            str(checkpoint_path), map_location=device, weights_only=False
        )
        arch = str(payload.get("model_arch", "CNN1D"))
        in_channels = int(payload.get("in_channels", 8))
        n_classes = int(payload["n_classes"])
        dropout = float(payload.get("dropout", 0.30))
        model = build_classifier(
            arch, in_channels=in_channels, n_classes=n_classes, dropout=dropout
        )
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        self._model = model
        self._device = torch.device(device)
        stats = FeatureStats.from_dict(payload["feature_stats"])
        self._mean = torch.from_numpy(stats.mean.astype(np.float32))
        self._std = torch.from_numpy(stats.std.astype(np.float32))
        self._stats = stats
        self.groups = groups
        self.grouped = grouped
        self.system_type = SystemType(str(payload["system_type"]))
        self.label_classes: tuple[str, ...] = tuple(payload["label_classes"])
        self.in_channels = in_channels
        self.checkpoint_path = Path(checkpoint_path)
        self._w_scales = weight_scales or collect_weight_scales(model)
        self._act_scales = act_scales or {}
        self._quant_logits = bool(groups.raw.get("quant_logits", False))

    def _ptq_forward(self, x_std_q: torch.Tensor) -> torch.Tensor:
        """CNN-1D walk with fake-quant weights and hidden activations."""

        model = self._model
        if not hasattr(model, "feature_extractor"):
            return model(x_std_q)

        x = x_std_q.transpose(1, 2)
        for name, mod in model.feature_extractor.named_children():
            qual = f"feature_extractor.{name}"
            if isinstance(mod, nn.Conv1d):
                w = fake_quant_torch(mod.weight, self._w_scales[qual])
                x = F.conv1d(x, w, mod.bias, stride=mod.stride, padding=mod.padding)
                if qual in self._act_scales:
                    x = fake_quant_torch(x, self._act_scales[qual])
            else:
                x = mod(x)

        linear_names = [
            name
            for name, mod in model.classifier.named_children()
            if isinstance(mod, nn.Linear)
        ]
        last_linear = linear_names[-1] if linear_names else None
        for name, mod in model.classifier.named_children():
            qual = f"classifier.{name}"
            if isinstance(mod, nn.Linear):
                w = fake_quant_torch(mod.weight, self._w_scales[qual])
                x = F.linear(x, w, mod.bias)
                if name != last_linear and qual in self._act_scales:
                    x = fake_quant_torch(x, self._act_scales[qual])
            else:
                x = mod(x)
        return x

    def run_logits(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3:
            raise ValueError(f"expected (B, T, F), got {x.shape}")
        x32 = np.asarray(x, dtype=np.float32)
        z = (x32 - self._stats.mean) / self._stats.std
        z_q = apply_grouped_quant(z, self.grouped)
        with torch.inference_mode():
            t = torch.from_numpy(z_q).to(self._device)
            logits = self._ptq_forward(t)
            return logits.detach().cpu().numpy().astype(np.float32, copy=False)


def build_hybrid_predictor(
    checkpoint_path: Path,
    *,
    x_calib_raw: np.ndarray,
    groups: HybridGroups | None = None,
    system: str = "bess",
) -> GroupedHybridPredictor:
    """Calibrate grouped input + CNN PTQ scales from a raw calibration set."""

    groups = groups or load_hybrid_groups()
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    stats = FeatureStats.from_dict(payload["feature_stats"])
    x_std = stats.apply(np.asarray(x_calib_raw, dtype=np.float32))
    grouped = calibrate_grouped_scales(x_std, groups, system)
    x_std_q = apply_grouped_quant(x_std, grouped)

    arch = str(payload.get("model_arch", "CNN1D"))
    model = build_classifier(
        arch,
        in_channels=int(payload.get("in_channels", 8)),
        n_classes=int(payload["n_classes"]),
        dropout=float(payload.get("dropout", 0.30)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    w_scales = collect_weight_scales(model)
    act_scales = collect_activation_scales(
        model, torch.from_numpy(x_std_q.astype(np.float32, copy=False))
    )
    return GroupedHybridPredictor(
        checkpoint_path,
        groups,
        grouped,
        weight_scales=w_scales,
        act_scales=act_scales,
    )
