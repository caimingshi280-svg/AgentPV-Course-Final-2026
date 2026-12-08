"""NASA PCoE Battery Aging ingest + reduced-task labels (Phase 4 / A5).

Isolated from AgentPV's 8-channel BESS/PV loaders. ``training.train``
hard-codes ``in_channels=8`` and ``SystemType``; NASA is 5 channels and
3 ageing classes, so this module owns its own arrays, splits, and
predictors.

Scientific lock: ``configs/nasa_transfer_protocol.yaml``. Do not retune
thresholds after seeing Macro-F1.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F  # noqa: N812

from models.factory import build_classifier
from quantization.hybrid_grouped import (
    GroupedScales,
    apply_grouped_quant,
    collect_activation_scales,
    collect_weight_scales,
    fake_quant_torch,
    minmax_scale,
)
from training.data import FeatureStats, LabelMap
from utils.logging_config import get_logger
from utils.paths import (
    CONFIGS_DIR,
    NASA_DIR,
    NASA_PROCESSED_DIR,
    NASA_RAW_DIR,
    NASA_SPLITS_DIR,
    ensure_dir,
)

log = get_logger(__name__)

DEFAULT_PROTOCOL_PATH: Path = CONFIGS_DIR / "nasa_transfer_protocol.yaml"
NASA_LABELS: tuple[str, ...] = ("normal_early", "capacity_fade", "resistance_rise")
NASA_LABEL_MAP = LabelMap(classes=NASA_LABELS)


@dataclass(frozen=True)
class NasaTransferProtocol:
    """Frozen NASA transfer protocol. Also duck-types HybridGroups."""

    path: Path
    raw: dict[str, Any]
    sha256: str

    @property
    def protocol_id(self) -> str:
        return str(self.raw["protocol_id"])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def window_size(self) -> int:
        return int(self.raw["window_size"])

    @property
    def cells(self) -> tuple[str, ...]:
        return tuple(str(c) for c in self.raw["cells"])

    @property
    def soh_fade_threshold(self) -> float:
        return float(self.raw["labels"]["soh_fade_threshold"])

    @property
    def re_rise_ratio(self) -> float:
        return float(self.raw["labels"]["re_rise_ratio"])

    @property
    def skip_if_missing_re(self) -> bool:
        return bool(self.raw["labels"].get("skip_if_missing_re", True))

    @property
    def split_ratio(self) -> tuple[float, float, float]:
        vals = [float(v) for v in self.raw["split_ratio"]]
        if len(vals) != 3:
            raise ValueError(f"split_ratio must have 3 entries, got {vals}")
        return vals[0], vals[1], vals[2]

    def feature_names(self, system: str = "nasa") -> tuple[str, ...]:  # noqa: ARG002
        return tuple(str(n) for n in self.raw["feature_names"])

    def sensitive_idx(self, system: str = "nasa") -> tuple[int, ...]:
        names = self.feature_names(system)
        return tuple(names.index(n) for n in self.raw["sensitive"])

    def standard_idx(self, system: str = "nasa") -> tuple[int, ...]:
        names = self.feature_names(system)
        return tuple(names.index(n) for n in self.raw["standard"])

    def offset_idx(self, system: str = "nasa") -> tuple[int, ...]:
        names = self.feature_names(system)
        return tuple(names.index(n) for n in self.raw.get("offset_channels", []))


def load_nasa_protocol(path: Path | None = None) -> NasaTransferProtocol:
    """Read and hash the NASA YAML (byte-for-byte, like Hard / hybrid)."""

    proto_path = (path or DEFAULT_PROTOCOL_PATH).resolve()
    text = proto_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"NASA protocol must be a mapping: {proto_path}")
    required = (
        "protocol_id",
        "seed",
        "cells",
        "window_size",
        "feature_names",
        "sensitive",
        "standard",
        "labels",
        "split_ratio",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise KeyError(f"NASA protocol missing keys {missing}: {proto_path}")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return NasaTransferProtocol(path=proto_path, raw=raw, sha256=digest)


def assign_label(
    *,
    soh: float,
    re_ratio: float,
    soh_fade_threshold: float,
    re_rise_ratio: float,
) -> str:
    """Locked 3-class rule. Priority: resistance_rise > capacity_fade."""

    if re_ratio > re_rise_ratio:
        return "resistance_rise"
    if soh < soh_fade_threshold:
        return "capacity_fade"
    return "normal_early"


def resample_to_unit_grid(t: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    """Interp ``y(t)`` onto ``u = (t-t0)/(tmax-t0)`` with ``n`` points."""

    t = np.asarray(t, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if t.size == 0 or y.size == 0:
        return np.full(n, np.nan, dtype=np.float32)
    if t.size != y.size:
        n_use = min(t.size, y.size)
        t, y = t[:n_use], y[:n_use]
    order = np.argsort(t)
    t, y = t[order], y[order]
    _, uniq = np.unique(t, return_index=True)
    t, y = t[uniq], y[uniq]
    if t.size == 1:
        return np.full(n, float(y[0]), dtype=np.float32)
    span = float(t[-1] - t[0])
    if span <= 0:
        return np.full(n, float(y[-1]), dtype=np.float32)
    u = (t - t[0]) / span
    grid = np.linspace(0.0, 1.0, n)
    return np.interp(grid, u, y).astype(np.float32)


def _scalar(value: Any) -> float:
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 0:
        return float("nan")
    return float(arr[0])


def parse_cell(mat_path: Path, cell: str) -> list[dict[str, Any]]:
    """Walk charge/discharge/impedance cycles; keep discharge windows only."""

    from scipy.io import loadmat

    payload = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    if cell not in payload:
        raise KeyError(f"{mat_path} missing top-level key {cell!r}")
    cycles = payload[cell].cycle
    last_re: float | None = None
    first_capacity: float | None = None
    first_re: float | None = None
    rows: list[dict[str, Any]] = []
    for cycle_idx, cycle in enumerate(cycles):
        kind = str(cycle.type)
        data = cycle.data
        if kind == "impedance":
            re_val = _scalar(getattr(data, "Re", np.nan))
            if np.isfinite(re_val) and re_val > 0:
                last_re = re_val
                if first_re is None:
                    first_re = re_val
            continue
        if kind != "discharge":
            continue
        capacity = _scalar(getattr(data, "Capacity", np.nan))
        if not np.isfinite(capacity) or capacity <= 0:
            continue
        if first_capacity is None:
            first_capacity = capacity
        voltage = np.asarray(data.Voltage_measured, dtype=np.float64)
        current = np.asarray(data.Current_measured, dtype=np.float64)
        temp = np.asarray(data.Temperature_measured, dtype=np.float64)
        time = np.asarray(data.Time, dtype=np.float64)
        rows.append(
            {
                "cell": cell,
                "cycle_idx": int(cycle_idx),
                "capacity": float(capacity),
                "c0": float(first_capacity),
                "re": None if last_re is None else float(last_re),
                "re0": None if first_re is None else float(first_re),
                "voltage": voltage,
                "current": current,
                "temperature": temp,
                "time": time,
            }
        )
    return rows


def build_windows(
    protocol: NasaTransferProtocol,
    raw_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return ``X (N,T,5)``, string ``y``, and per-window meta."""

    raw_dir = raw_dir or NASA_RAW_DIR
    window = protocol.window_size
    names = protocol.feature_names()
    if names != ("V", "I", "T", "SoH", "Re"):
        raise ValueError(f"locked feature_names expected V,I,T,SoH,Re; got {names}")
    xs: list[np.ndarray] = []
    ys: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    skipped_no_re = 0
    for cell in protocol.cells:
        mat_path = raw_dir / f"{cell}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"NASA cell missing: {mat_path}")
        for row in parse_cell(mat_path, cell):
            if row["re"] is None or row["re0"] is None:
                skipped_no_re += 1
                if protocol.skip_if_missing_re:
                    continue
                raise ValueError(f"{cell} cycle {row['cycle_idx']} has no EIS Re")
            soh = float(row["capacity"] / row["c0"])
            re_ratio = float(row["re"] / row["re0"])
            label = assign_label(
                soh=soh,
                re_ratio=re_ratio,
                soh_fade_threshold=protocol.soh_fade_threshold,
                re_rise_ratio=protocol.re_rise_ratio,
            )
            v = resample_to_unit_grid(row["time"], row["voltage"], window)
            i = resample_to_unit_grid(row["time"], row["current"], window)
            t = resample_to_unit_grid(row["time"], row["temperature"], window)
            if not (np.isfinite(v).all() and np.isfinite(i).all() and np.isfinite(t).all()):
                continue
            soh_ch = np.full(window, soh, dtype=np.float32)
            re_ch = np.full(window, float(row["re"]), dtype=np.float32)
            window_x = np.stack([v, i, t, soh_ch, re_ch], axis=1).astype(np.float32)
            xs.append(window_x)
            ys.append(label)
            meta_rows.append(
                {
                    "sample_idx": len(xs) - 1,
                    "cell": cell,
                    "cycle_idx": row["cycle_idx"],
                    "label": label,
                    "capacity": row["capacity"],
                    "c0": row["c0"],
                    "soh": soh,
                    "re": row["re"],
                    "re0": row["re0"],
                    "re_ratio": re_ratio,
                    "system_type": "NASA",
                    "operating_condition": "discharge",
                }
            )
    if not xs:
        raise RuntimeError("NASA ingest produced zero windows")
    x = np.stack(xs, axis=0)
    y = np.asarray(ys, dtype=np.str_)
    meta = pd.DataFrame(meta_rows)
    log.info(
        "nasa_windows_built",
        extra={
            "n": int(x.shape[0]),
            "skipped_no_re": skipped_no_re,
            "counts": {k: int(v) for k, v in meta["label"].value_counts().items()},
        },
    )
    return x, y, meta


def write_splits(
    meta: pd.DataFrame,
    protocol: NasaTransferProtocol,
    splits_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Stratified 70/15/15 by label. Returns split → sample_idx."""

    splits_dir = ensure_dir(splits_dir or NASA_SPLITS_DIR)
    idx = meta["sample_idx"].to_numpy(dtype=np.int64)
    labels = meta["label"].to_numpy()
    train_frac, val_frac, test_frac = protocol.split_ratio
    rest_frac = val_frac + test_frac
    train_idx, rest_idx = train_test_split(
        idx,
        test_size=rest_frac,
        random_state=protocol.seed,
        stratify=labels,
    )
    rest_labels = meta.set_index("sample_idx").loc[rest_idx, "label"].to_numpy()
    val_share = val_frac / rest_frac
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=1.0 - val_share,
        random_state=protocol.seed,
        stratify=rest_labels,
    )
    by_split = {
        "train": np.sort(np.asarray(train_idx, dtype=np.int64)),
        "val": np.sort(np.asarray(val_idx, dtype=np.int64)),
        "test": np.sort(np.asarray(test_idx, dtype=np.int64)),
    }
    for name, sample_idx in by_split.items():
        sub = meta.set_index("sample_idx").loc[sample_idx].reset_index()
        sub[["sample_idx", "cell", "system_type", "label", "operating_condition"]].to_csv(
            splits_dir / f"{name}.csv", index=False
        )
    return by_split


def ingest(
    protocol: NasaTransferProtocol | None = None,
    *,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse .mat files, write npz/csv/version.json, return a summary dict."""

    protocol = protocol or load_nasa_protocol()
    processed_dir = ensure_dir(processed_dir or NASA_PROCESSED_DIR)
    splits_dir = ensure_dir(splits_dir or NASA_SPLITS_DIR)
    x, y, meta = build_windows(protocol, raw_dir=raw_dir)
    np.savez_compressed(processed_dir / "X_nasa.npz", X=x)
    np.savez_compressed(processed_dir / "y_nasa.npz", y=y)
    meta.to_csv(processed_dir / "meta_nasa.csv", index=False)
    splits = write_splits(meta, protocol, splits_dir=splits_dir)
    counts = {k: int(v) for k, v in meta["label"].value_counts().items()}
    summary = {
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.sha256,
        "citation": protocol.raw.get("citation"),
        "cells": list(protocol.cells),
        "n_windows": int(x.shape[0]),
        "window_size": int(x.shape[1]),
        "n_features": int(x.shape[2]),
        "feature_names": list(protocol.feature_names()),
        "label_counts": counts,
        "split_sizes": {k: int(v.size) for k, v in splits.items()},
        "soh_fade_threshold": protocol.soh_fade_threshold,
        "re_rise_ratio": protocol.re_rise_ratio,
        "seed": protocol.seed,
    }
    (NASA_DIR / "version.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def load_nasa_arrays(
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    split: str = "train",
) -> tuple[np.ndarray, np.ndarray]:
    """Raw ``(X, y_str)`` for one NASA split. No standardisation."""

    processed_dir = processed_dir or NASA_PROCESSED_DIR
    splits_dir = splits_dir or NASA_SPLITS_DIR
    x = np.load(processed_dir / "X_nasa.npz")["X"]
    y = np.load(processed_dir / "y_nasa.npz")["y"]
    split_df = pd.read_csv(splits_dir / f"{split}.csv")
    idx = split_df["sample_idx"].to_numpy(dtype=np.int64)
    return x[idx], y[idx]


def calibrate_static_scales(x_std: np.ndarray) -> GroupedScales:
    """Shared MinMax over all channels; no window offset. Static INT8 control."""

    if x_std.ndim != 3:
        raise ValueError(f"expected (N, T, F), got {x_std.shape}")
    n_feat = x_std.shape[-1]
    shared = minmax_scale(x_std)
    return GroupedScales(
        scale=np.full(n_feat, shared, dtype=np.float32),
        offset_idx=(),
        sensitive_idx=(),
        standard_idx=tuple(range(n_feat)),
    )


class NasaCnnPredictor:
    """NASA CNN-1D predictor. Optional grouped/static input INT8 + CNN PTQ."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        grouped: GroupedScales | None = None,
        device: str = "cpu",
        weight_scales: dict[str, torch.Tensor] | None = None,
        act_scales: dict[str, torch.Tensor] | None = None,
        quant_logits: bool = False,
    ) -> None:
        payload = torch.load(
            str(checkpoint_path), map_location=device, weights_only=False
        )
        arch = str(payload.get("model_arch", "CNN1D"))
        in_channels = int(payload.get("in_channels", 5))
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
        self._stats = stats
        self.grouped = grouped
        self.label_classes: tuple[str, ...] = tuple(payload["label_classes"])
        self.in_channels = in_channels
        self.checkpoint_path = Path(checkpoint_path)
        self._w_scales = weight_scales or (
            collect_weight_scales(model) if grouped is not None else {}
        )
        self._act_scales = act_scales or {}
        self._quant_logits = quant_logits

    def _ptq_forward(self, x_std_q: torch.Tensor) -> torch.Tensor:
        model = self._model
        if self.grouped is None:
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
                is_logit = name == last_linear
                if (not is_logit or self._quant_logits) and qual in self._act_scales:
                    x = fake_quant_torch(x, self._act_scales[qual])
            else:
                x = mod(x)
        return x

    def run_logits(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3:
            raise ValueError(f"expected (B, T, F), got {x.shape}")
        x32 = np.asarray(x, dtype=np.float32)
        z = self._stats.apply(x32)
        if self.grouped is not None:
            z = apply_grouped_quant(z, self.grouped)
        with torch.inference_mode():
            t = torch.from_numpy(np.asarray(z, dtype=np.float32)).to(self._device)
            logits = self._ptq_forward(t)
            return logits.detach().cpu().numpy().astype(np.float32, copy=False)


def build_nasa_quant_predictor(
    checkpoint_path: Path,
    *,
    x_calib_raw: np.ndarray,
    grouped: GroupedScales,
    quant_logits: bool = False,
) -> NasaCnnPredictor:
    """Calibrate CNN weight/activation PTQ on already-grouped inputs."""

    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    stats = FeatureStats.from_dict(payload["feature_stats"])
    x_std = stats.apply(np.asarray(x_calib_raw, dtype=np.float32))
    x_std_q = apply_grouped_quant(x_std, grouped)
    predictor = NasaCnnPredictor(checkpoint_path, grouped=grouped)
    model = predictor._model
    w_scales = collect_weight_scales(model)
    act_scales = collect_activation_scales(
        model, torch.from_numpy(x_std_q.astype(np.float32, copy=False))
    )
    return NasaCnnPredictor(
        checkpoint_path,
        grouped=grouped,
        weight_scales=w_scales,
        act_scales=act_scales,
        quant_logits=quant_logits,
    )
