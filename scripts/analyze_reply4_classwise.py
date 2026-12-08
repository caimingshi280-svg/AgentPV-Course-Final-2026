"""Reply-4 Phase A1/A2: class-wise F1 + confusion analysis from locked summaries.

Reads existing ``reports/research/bess/seed_*/**/summary.json`` (no retrain).
Writes tables, figures, and a markdown report under
``reports/research/reply4_negative_result/``.

Usage (repo root)::

    python scripts/analyze_reply4_classwise.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils.paths import PROJECT_ROOT, ensure_dir

SEEDS = (42, 43, 44, 45, 46)
VARIANTS = (
    "pytorch_fp32",
    "onnx_int8_static",
    "onnx_int8_entropy",
    "onnx_int8_perchannel",
    "grouped_hybrid_int8",
)
VARIANT_LABEL = {
    "pytorch_fp32": "FP32",
    "onnx_int8_static": "Static INT8",
    "onnx_int8_entropy": "Entropy/KL INT8",
    "onnx_int8_perchannel": "Per-channel INT8",
    "grouped_hybrid_int8": "Grouped hybrid INT8",
}
SHORT = {
    "BESS_Normal": "Normal",
    "Capacity_fade": "Cap. fade",
    "Internal_resistance_increase": "IR↑",
    "Thermal_anomaly": "Thermal",
    "Cell_imbalance": "Imbalance",
}
BESS_ROOT = PROJECT_ROOT / "reports" / "research" / "bess"
OUT_DIR = PROJECT_ROOT / "reports" / "research" / "reply4_negative_result"
NORMAL_IDX = 0
THERMAL_IDX = 3


def _load(seed: int, variant: str) -> dict:
    path = BESS_ROOT / f"seed_{seed}" / variant / "summary.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _per_class_f1(summary: dict) -> dict[str, float]:
    return {
        row["label"]: float(row["f1"])
        for row in summary["classification_report"]["per_class"]
    }


def _cm(summary: dict) -> np.ndarray:
    return np.asarray(summary["confusion_matrix"]["matrix"], dtype=np.float64)


def _labels(summary: dict) -> list[str]:
    return list(summary["confusion_matrix"]["labels"])


def _pair_rates(cm: np.ndarray) -> dict[str, float]:
    """Normal↔Thermal off-diagonal rates conditioned on true class support."""
    n_support = cm[NORMAL_IDX].sum()
    t_support = cm[THERMAL_IDX].sum()
    n2t = cm[NORMAL_IDX, THERMAL_IDX] / max(n_support, 1.0)
    t2n = cm[THERMAL_IDX, NORMAL_IDX] / max(t_support, 1.0)
    total = cm.sum()
    pair_share = (
        cm[NORMAL_IDX, THERMAL_IDX] + cm[THERMAL_IDX, NORMAL_IDX]
    ) / max(total, 1.0)
    return {
        "normal_to_thermal": float(n2t),
        "thermal_to_normal": float(t2n),
        "pair_error_share": float(pair_share),
        "normal_support": float(n_support),
        "thermal_support": float(t_support),
    }


def aggregate() -> dict:
    class_names: list[str] | None = None
    f1_by_variant: dict[str, dict[str, list[float]]] = {v: {} for v in VARIANTS}
    macro: dict[str, list[float]] = {v: [] for v in VARIANTS}
    pair: dict[str, list[dict[str, float]]] = {v: [] for v in VARIANTS}
    cms: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTS}

    for seed in SEEDS:
        for variant in VARIANTS:
            summary = _load(seed, variant)
            if class_names is None:
                class_names = _labels(summary)
            f1s = _per_class_f1(summary)
            for label, value in f1s.items():
                f1_by_variant[variant].setdefault(label, []).append(value)
            macro[variant].append(
                float(summary["classification_report"]["macro_f1"])
            )
            cm = _cm(summary)
            cms[variant].append(cm)
            pair[variant].append(_pair_rates(cm))

    assert class_names is not None
    return {
        "class_names": class_names,
        "f1_by_variant": f1_by_variant,
        "macro": macro,
        "pair": pair,
        "cms": cms,
        "seed42": {v: _load(42, v) for v in VARIANTS},
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def write_classwise_figure(data: dict, out_dir: Path) -> Path:
    class_names: list[str] = data["class_names"]
    x = np.arange(len(class_names))
    width = 0.16
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=140)
    for i, variant in enumerate(VARIANTS):
        means = []
        stds = []
        for label in class_names:
            m, s = _mean_std(data["f1_by_variant"][variant][label])
            means.append(m)
            stds.append(s)
        offset = (i - (len(VARIANTS) - 1) / 2) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=2,
            label=VARIANT_LABEL[variant],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in class_names])
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("Per-class F1 (mean ± std, 5 seeds)")
    ax.set_title("Hard BESS: class-wise F1 across quantization variants")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    path = out_dir / "classwise_f1_by_variant.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_confusion_diff_figure(data: dict, out_dir: Path) -> Path:
    """Seed-42 FP32 vs hybrid absolute difference (hybrid − FP32)."""
    labels = data["class_names"]
    fp32 = _cm(data["seed42"]["pytorch_fp32"])
    hybrid = _cm(data["seed42"]["grouped_hybrid_int8"])
    diff = hybrid - fp32
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=140)
    matrices = (fp32, hybrid, diff)
    titles = ("FP32 (seed 42)", "Hybrid INT8 (seed 42)", "Hybrid − FP32")
    for ax, mat, title in zip(axes, matrices, titles):
        if title.startswith("Hybrid −"):
            vmax = max(abs(mat.min()), abs(mat.max()), 1)
            im = ax.imshow(mat, cmap="bwr", vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(mat, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels([SHORT[c] for c in labels], rotation=45, ha="right")
        ax.set_yticklabels([SHORT[c] for c in labels])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = int(mat[i, j])
                ax.text(j, i, f"{val}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("True class")
    fig.suptitle("Confusion matrices: restoring occupancy barely moves errors", y=1.02)
    fig.tight_layout()
    path = out_dir / "confusion_fp32_vs_hybrid_seed42.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def write_pair_figure(data: dict, out_dir: Path) -> Path:
    variants = list(VARIANTS)
    metrics = ("normal_to_thermal", "thermal_to_normal", "pair_error_share")
    metric_names = (
        "Normal→Thermal | true Normal",
        "Thermal→Normal | true Thermal",
        "N↔T errors / all samples",
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=140)
    x = np.arange(len(variants))
    for ax, key, name in zip(axes, metrics, metric_names):
        means, stds = [], []
        for variant in variants:
            vals = [row[key] for row in data["pair"][variant]]
            m, s = _mean_std(vals)
            means.append(m)
            stds.append(s)
        ax.bar(x, means, yerr=stds, capsize=3, color="#2E86AB")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [VARIANT_LABEL[v].replace(" INT8", "") for v in variants],
            rotation=30,
            ha="right",
            fontsize=8,
        )
        ax.set_ylim(0, max(0.55, max(means) * 1.25))
        ax.set_title(name, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.01, f"{m:.2f}", ha="center", fontsize=7)
    fig.suptitle("Normal↔Thermal confusion persists under all INT8 variants", y=1.05)
    fig.tight_layout()
    path = out_dir / "normal_thermal_pair_rates.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(data: dict, figures: dict[str, Path], out_dir: Path) -> Path:
    class_names: list[str] = data["class_names"]
    lines: list[str] = []
    lines.append("# Reply-4 Phase A1/A2 — Class-wise & Normal–Thermal analysis")
    lines.append("")
    lines.append("**Source**: locked Hard BESS five-seed summaries (`seed_42`–`46`).")
    lines.append("**No YAML retune; no retrain.** Generated by `scripts/analyze_reply4_classwise.py`.")
    lines.append("")
    lines.append("## 1. Macro-F1 (unchanged story)")
    lines.append("")
    lines.append("| Variant | Macro-F1 (mean ± std) |")
    lines.append("|---------|------------------------|")
    for variant in VARIANTS:
        m, s = _mean_std(data["macro"][variant])
        lines.append(f"| {VARIANT_LABEL[variant]} | {m:.4f} ± {s:.4f} |")
    lines.append("")
    fp32_m, _ = _mean_std(data["macro"]["pytorch_fp32"])
    hyb_m, _ = _mean_std(data["macro"]["grouped_hybrid_int8"])
    st_m, _ = _mean_std(data["macro"]["onnx_int8_static"])
    lines.append(
        f"Hybrid − static = **{hyb_m - st_m:+.4f}**; hybrid − FP32 = **{hyb_m - fp32_m:+.4f}**."
    )
    lines.append("")
    lines.append("## 2. Per-class F1 (5-seed mean ± std)")
    lines.append("")
    header = "| Class | " + " | ".join(VARIANT_LABEL[v] for v in VARIANTS) + " |"
    sep = "|-------|" + "|".join(["--------"] * len(VARIANTS)) + "|"
    lines.append(header)
    lines.append(sep)
    for label in class_names:
        cells = [SHORT[label]]
        for variant in VARIANTS:
            m, s = _mean_std(data["f1_by_variant"][variant][label])
            cells.append(f"{m:.3f}±{s:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"![class-wise F1]({figures['classwise'].name})")
    lines.append("")
    lines.append("### Reading")
    lines.append("")
    lines.append(
        "- **Normal** and **Thermal** have the lowest mean per-class F1 "
        "under FP32 and every INT8 variant."
    )
    lines.append(
        "- Cap. fade / IR↑ / Imbalance stay high; restoring narrow-channel codes "
        "does **not** selectively lift Normal or Thermal."
    )
    lines.append(
        "- Hybrid vs static per-class deltas are ≤ ~0.01 on average — consistent "
        "with Macro-F1 Δ≈0."
    )
    lines.append("")
    lines.append("## 3. Normal↔Thermal confusion rates (5-seed)")
    lines.append("")
    lines.append(
        "| Variant | Normal→Thermal | Thermal→Normal | N↔T share of all samples |"
    )
    lines.append(
        "|---------|----------------|----------------|--------------------------|"
    )
    for variant in VARIANTS:
        n2t = _mean_std([r["normal_to_thermal"] for r in data["pair"][variant]])
        t2n = _mean_std([r["thermal_to_normal"] for r in data["pair"][variant]])
        share = _mean_std([r["pair_error_share"] for r in data["pair"][variant]])
        lines.append(
            f"| {VARIANT_LABEL[variant]} | "
            f"{n2t[0]:.3f}±{n2t[1]:.3f} | "
            f"{t2n[0]:.3f}±{t2n[1]:.3f} | "
            f"{share[0]:.3f}±{share[1]:.3f} |"
        )
    lines.append("")
    lines.append(f"![pair rates]({figures['pair'].name})")
    lines.append("")
    lines.append("## 4. Seed-42 confusion: FP32 vs hybrid")
    lines.append("")
    lines.append(f"![confusion diff]({figures['cm_diff'].name})")
    lines.append("")
    fp32_cm = _cm(data["seed42"]["pytorch_fp32"])
    hyb_cm = _cm(data["seed42"]["grouped_hybrid_int8"])
    diff = hyb_cm - fp32_cm
    lines.append(
        f"- Seed 42 Normal→Thermal: FP32 **{int(fp32_cm[0, 3])}** → hybrid "
        f"**{int(hyb_cm[0, 3])}** (Δ={int(diff[0, 3])})."
    )
    lines.append(
        f"- Seed 42 Thermal→Normal: FP32 **{int(fp32_cm[3, 0])}** → hybrid "
        f"**{int(hyb_cm[3, 0])}** (Δ={int(diff[3, 0])})."
    )
    lines.append(
        "- Off-diagonal mass barely moves; hybrid does not dissolve the FP32 "
        "Normal–Thermal overlap."
    )
    lines.append("")
    lines.append("## 5. Evidence chain for the negative result (A2)")
    lines.append("")
    lines.append(
        "1. **Occupancy can be restored** (Phase 2 channel figures) while "
        "**Macro-F1 does not rise** (table above)."
    )
    lines.append(
        "2. Weakness is **class-local**: Normal/Thermal stay low in FP32; INT8 "
        "variants inherit the same pattern."
    )
    lines.append(
        "3. **Pair confusion rates** stay ~0.3–0.5 within those classes across "
        "all quantizers — not an INT8-only artifact."
    )
    lines.append(
        "4. Therefore the scientific claim should be: *restoring input-code "
        "resolution is insufficient when the FP32 decision boundary already "
        "confuses Normal↔Thermal*; hybrid is a controlled intervention, not an "
        "accuracy method."
    )
    lines.append("")
    lines.append("## 6. Next (A3/A4)")
    lines.append("")
    lines.append(
        "- A3: test whether restored channels (SOC/SoH/σV/…) drive Normal↔Thermal "
        "separability."
    )
    lines.append(
        "- A4: same-window static vs hybrid — fraction of windows where codes "
        "change but argmax class does not."
    )
    lines.append("")

    path = out_dir / "analysis.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Machine-readable dump for later manuscript tables
    export = {
        "macro_mean_std": {
            v: {"mean": _mean_std(data["macro"][v])[0], "std": _mean_std(data["macro"][v])[1]}
            for v in VARIANTS
        },
        "per_class_mean_std": {
            v: {
                label: {
                    "mean": _mean_std(data["f1_by_variant"][v][label])[0],
                    "std": _mean_std(data["f1_by_variant"][v][label])[1],
                }
                for label in class_names
            }
            for v in VARIANTS
        },
        "pair_mean_std": {
            v: {
                key: {
                    "mean": _mean_std([r[key] for r in data["pair"][v]])[0],
                    "std": _mean_std([r[key] for r in data["pair"][v]])[1],
                }
                for key in (
                    "normal_to_thermal",
                    "thermal_to_normal",
                    "pair_error_share",
                )
            }
            for v in VARIANTS
        },
    }
    (out_dir / "aggregate.json").write_text(
        json.dumps(export, indent=2), encoding="utf-8"
    )
    return path


def main() -> None:
    ensure_dir(OUT_DIR)
    data = aggregate()
    figures = {
        "classwise": write_classwise_figure(data, OUT_DIR),
        "cm_diff": write_confusion_diff_figure(data, OUT_DIR),
        "pair": write_pair_figure(data, OUT_DIR),
    }
    report = write_report(data, figures, OUT_DIR)
    print(f"Wrote {report}")
    for name, path in figures.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
