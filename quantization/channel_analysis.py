"""BESS channel failure analysis for C1 (Phase 2).

Shows why per-tensor MinMax starves narrow-dynamic channels of INT8 bins
on the locked Hard split, versus the grouped hybrid allocation.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quantization.hybrid_grouped import (
    GroupedScales,
    HybridGroups,
    apply_window_offset,
    calibrate_grouped_scales,
    fake_quant_numpy,
    minmax_scale,
)
from training.data import FeatureStats
from utils.paths import ensure_dir

plt.rcParams.update({"figure.dpi": 120, "font.size": 9})


def occupied_bins(x: np.ndarray, scale: float | np.ndarray, qmax: float = 127.0) -> int:
    s = np.maximum(np.asarray(scale, dtype=np.float64), 1e-12)
    q = np.clip(np.round(x / s), -qmax, qmax)
    return int(np.unique(q).size)


def write_failure_figures(
    *,
    x_std: np.ndarray,
    y: np.ndarray,
    stats: FeatureStats,
    groups: HybridGroups,
    system: str,
    out_dir: Path,
) -> dict[str, Path]:
    """Write three PNGs. ``x_std`` is train-standardised Hard windows."""

    ensure_dir(out_dir)
    names = list(groups.feature_names(system))
    grouped = calibrate_grouped_scales(x_std, groups, system)
    residual, _ = apply_window_offset(x_std, grouped.offset_idx)
    global_s = minmax_scale(residual)

    paths: dict[str, Path] = {}
    paths["range"] = _plot_channel_range(x_std, names, out_dir)
    paths["bins"] = _plot_bin_occupancy(
        residual, names, global_s, grouped, out_dir
    )
    paths["class_mean"] = _plot_class_means(x_std, y, names, out_dir)
    return paths


def _plot_channel_range(x_std: np.ndarray, names: list[str], out_dir: Path) -> Path:
    ptp = np.ptp(x_std.reshape(-1, x_std.shape[-1]), axis=0)
    std = x_std.reshape(-1, x_std.shape[-1]).std(axis=0)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    idx = np.arange(len(names))
    ax.bar(idx - 0.18, ptp, width=0.36, label="peak-to-peak (z-score)")
    ax.bar(idx + 0.18, std, width=0.36, label="std (z-score)")
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("after train z-score")
    ax.set_title("BESS Hard — per-channel range after standardisation")
    ax.legend(frameon=False)
    ax.axhline(1.0, color="grey", lw=0.6, ls="--")
    fig.tight_layout()
    path = out_dir / "bess_channel_range.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_bin_occupancy(
    residual: np.ndarray,
    names: list[str],
    global_s: float,
    grouped: GroupedScales,
    out_dir: Path,
) -> Path:
    global_bins = [
        occupied_bins(residual[:, :, i], global_s) for i in range(len(names))
    ]
    grouped_q = fake_quant_numpy(residual, grouped.scale.reshape(1, 1, -1))
    grouped_bins = [
        int(np.unique(np.round(grouped_q[:, :, i] / grouped.scale[i])).size)
        for i in range(len(names))
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    idx = np.arange(len(names))
    ax.bar(idx - 0.18, global_bins, width=0.36, label="shared MinMax (static)")
    ax.bar(idx + 0.18, grouped_bins, width=0.36, label="grouped hybrid")
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("occupied INT8 codes")
    ax.set_title("BESS Hard — INT8 bin occupancy after z-score")
    ax.legend(frameon=False)
    ax.set_ylim(0, 130)
    fig.tight_layout()
    path = out_dir / "bess_int8_bins.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_class_means(
    x_std: np.ndarray, y: np.ndarray, names: list[str], out_dir: Path
) -> Path:
    focus = [n for n in ("SOC", "R_est", "sigma_V", "T") if n in names]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True)
    t = np.arange(x_std.shape[1])
    classes = sorted(set(str(v) for v in y.tolist()))
    for ax, feat in zip(axes.ravel(), focus, strict=False):
        fi = names.index(feat)
        for cls in classes:
            mask = y == cls
            mean_t = x_std[mask, :, fi].mean(axis=0)
            ax.plot(t, mean_t, lw=1.1, label=cls.replace("_", " "))
        ax.set_title(feat)
        ax.set_ylabel("z-score")
    axes[1, 0].set_xlabel("t (s)")
    axes[1, 1].set_xlabel("t (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.suptitle("BESS Hard — class-conditional mean trajectories (z-score)")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    path = out_dir / "bess_class_mean_trajectories.png"
    fig.savefig(path)
    plt.close(fig)
    return path
