"""Architecture-agnostic fake-quant PTQ for Linear / MultiheadAttention.

Used for the Tiny Transformer INT8 comparison (ORT QDQ export remains
CNN-1D-only). Weights and hidden activations use per-tensor MinMax;
logits (final Linear named ``head``) keep FP32 activations, matching
the CNN hybrid protocol.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from quantization.hybrid_grouped import (
    QMAX,
    GroupedScales,
    _EPS,
    apply_grouped_quant,
    calibrate_grouped_scales,
    fake_quant_numpy,
    fake_quant_torch,
    load_hybrid_groups,
    minmax_scale,
)
from training.data import FeatureStats

_LAST_LINEAR_NAMES = frozenset({"head", "classifier.2", "classifier.3"})


def _minmax_tensor_scale(t: torch.Tensor) -> torch.Tensor:
    amax = t.detach().abs().max().clamp_min(_EPS)
    return amax / QMAX


def iter_quant_params(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    """Named weight tensors to fake-quant (Linear + MHA projections)."""

    out: list[tuple[str, torch.Tensor]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            out.append((f"{name}.weight", mod.weight))
        elif isinstance(mod, nn.MultiheadAttention):
            if mod.in_proj_weight is not None:
                out.append((f"{name}.in_proj_weight", mod.in_proj_weight))
            out.append((f"{name}.out_proj.weight", mod.out_proj.weight))
    return out


def iter_act_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Modules whose *outputs* get activation fake-quant (except final head)."""

    out: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.MultiheadAttention, nn.Conv1d)):
            leaf = name.split(".")[-1]
            if leaf == "head" or name.endswith(".head"):
                continue
            out.append((name, mod))
    return out


def collect_weight_scales_generic(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: _minmax_tensor_scale(w.data) for name, w in iter_quant_params(model)}


def collect_activation_scales_generic(
    model: nn.Module,
    x_std_q: torch.Tensor,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    model.eval()
    ranges: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks: list[Any] = []

    def _hook(name: str):
        def fn(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            y = out[0].detach() if isinstance(out, tuple) else out.detach()
            lo = y.amin()
            hi = y.amax()
            if name in ranges:
                lo = torch.minimum(ranges[name][0], lo)
                hi = torch.maximum(ranges[name][1], hi)
            ranges[name] = (lo, hi)

        return fn

    for name, mod in iter_act_modules(model):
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


@contextmanager
def _patched_weights(
    model: nn.Module, w_scales: dict[str, torch.Tensor]
) -> Iterator[None]:
    backups: dict[str, torch.Tensor] = {}
    params = dict(model.named_parameters())
    for name, scale in w_scales.items():
        if name not in params:
            continue
        p = params[name]
        backups[name] = p.data.clone()
        p.data.copy_(fake_quant_torch(p.data, scale))
    try:
        yield
    finally:
        for name, data in backups.items():
            params[name].data.copy_(data)


@contextmanager
def _activation_hooks(
    model: nn.Module, act_scales: dict[str, torch.Tensor]
) -> Iterator[None]:
    hooks: list[Any] = []

    def _make(name: str, scale: torch.Tensor):
        def fn(_mod: nn.Module, _inp: tuple, out: torch.Tensor):
            if isinstance(out, tuple):
                # MHA returns (attn_out, weights) when need_weights=True; default False
                q0 = fake_quant_torch(out[0], scale)
                return (q0,) + out[1:]
            return fake_quant_torch(out, scale)

        return fn

    for name, mod in iter_act_modules(model):
        if name in act_scales:
            hooks.append(mod.register_forward_hook(_make(name, act_scales[name])))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def ptq_logits(
    model: nn.Module,
    x_std_q: np.ndarray | torch.Tensor,
    w_scales: dict[str, torch.Tensor],
    act_scales: dict[str, torch.Tensor],
    *,
    batch: int = 256,
) -> np.ndarray:
    """Forward with fake-quant weights + hidden activations."""

    if isinstance(x_std_q, np.ndarray):
        x_all = x_std_q.astype(np.float32, copy=False)
    else:
        x_all = x_std_q.detach().cpu().numpy().astype(np.float32, copy=False)

    outs: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        with _patched_weights(model, w_scales), _activation_hooks(model, act_scales):
            for i in range(0, x_all.shape[0], batch):
                t = torch.from_numpy(x_all[i : i + batch])
                logits = model(t)
                outs.append(logits.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(outs, axis=0)


def static_input_scales(x_std: np.ndarray) -> np.ndarray:
    shared = minmax_scale(x_std)
    return np.full(x_std.shape[-1], shared, dtype=np.float32)


def apply_static_input_quant(x_std: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return fake_quant_numpy(x_std, scales.reshape(1, 1, -1))


class GenericInt8Predictor:
    """Raw window → z-score → input INT8 → generic Linear/MHA PTQ."""

    def __init__(
        self,
        model: nn.Module,
        stats: FeatureStats,
        *,
        input_mode: str,
        grouped: GroupedScales | None,
        static_scales: np.ndarray | None,
        w_scales: dict[str, torch.Tensor],
        act_scales: dict[str, torch.Tensor],
        label_classes: tuple[str, ...],
        system_type,
        checkpoint_path,
    ) -> None:
        self._model = model
        self._stats = stats
        self.input_mode = input_mode
        self.grouped = grouped
        self.static_scales = static_scales
        self._w_scales = w_scales
        self._act_scales = act_scales
        self.label_classes = label_classes
        self.system_type = system_type
        self.checkpoint_path = checkpoint_path
        self.in_channels = int(stats.mean.shape[0])

    def run_logits(self, x: np.ndarray) -> np.ndarray:
        z = self._stats.apply(np.asarray(x, dtype=np.float32))
        if self.input_mode == "fp32":
            z_q = z
        elif self.input_mode == "static":
            assert self.static_scales is not None
            z_q = apply_static_input_quant(z, self.static_scales)
        elif self.input_mode == "hybrid":
            assert self.grouped is not None
            z_q = apply_grouped_quant(z, self.grouped)
        else:
            raise ValueError(self.input_mode)
        if self.input_mode == "fp32" and not self._w_scales:
            with torch.inference_mode():
                return (
                    self._model(torch.from_numpy(z_q))
                    .cpu()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
        return ptq_logits(self._model, z_q, self._w_scales, self._act_scales)


def build_transformer_int8_bundle(
    checkpoint_path,
    *,
    x_calib_raw: np.ndarray,
    system: str = "bess",
) -> dict[str, GenericInt8Predictor]:
    """Build FP32 / static-PTQ / hybrid-PTQ predictors for one checkpoint."""

    from api.schemas import SystemType
    from models.factory import build_classifier

    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    stats = FeatureStats.from_dict(payload["feature_stats"])
    model = build_classifier(
        str(payload.get("model_arch", "TinyTransformer")),
        in_channels=int(payload.get("in_channels", 8)),
        n_classes=int(payload["n_classes"]),
        dropout=float(payload.get("dropout", 0.30)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    z_calib = stats.apply(np.asarray(x_calib_raw, dtype=np.float32))
    groups = load_hybrid_groups()
    grouped = calibrate_grouped_scales(z_calib, groups, system)
    static_scales = static_input_scales(z_calib)

    z_static = apply_static_input_quant(z_calib, static_scales)
    z_hybrid = apply_grouped_quant(z_calib, grouped)

    w_scales = collect_weight_scales_generic(model)
    # Calibrate activations on the matching input-quant regime (fair).
    act_static = collect_activation_scales_generic(
        model, torch.from_numpy(z_static.astype(np.float32, copy=False))
    )
    act_hybrid = collect_activation_scales_generic(
        model, torch.from_numpy(z_hybrid.astype(np.float32, copy=False))
    )

    label_classes = tuple(payload["label_classes"])
    system_type = SystemType(str(payload["system_type"]))
    common = dict(
        model=model,
        stats=stats,
        label_classes=label_classes,
        system_type=system_type,
        checkpoint_path=checkpoint_path,
    )
    return {
        "fp32": GenericInt8Predictor(
            **common,
            input_mode="fp32",
            grouped=None,
            static_scales=None,
            w_scales={},
            act_scales={},
        ),
        "static_ptq": GenericInt8Predictor(
            **common,
            input_mode="static",
            grouped=None,
            static_scales=static_scales,
            w_scales=w_scales,
            act_scales=act_static,
        ),
        "hybrid_ptq": GenericInt8Predictor(
            **common,
            input_mode="hybrid",
            grouped=grouped,
            static_scales=None,
            w_scales=w_scales,
            act_scales=act_hybrid,
        ),
    }
