"""Tiny Transformer INT8 comparison on Hard BESS (Reply-4 B1).

ORT QDQ export remains CNN-1D-only. This script uses the same scientific
knobs as the CNN hybrid study under PyTorch fake-quant:

* shared MinMax input + Linear/MHA weight-act PTQ (``static_ptq``)
* grouped-hybrid input + matching PTQ (``hybrid_ptq``)
* FP32 reference

Activation scales are calibrated **per input regime** (no mismatched scales).

Usage::

    python scripts/run_tiny_transformer_int8.py
    python scripts/run_tiny_transformer_int8.py --seeds 42
    python scripts/run_tiny_transformer_int8.py --skip-train
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from api.schemas import SplitName, SystemType
from evaluation.metrics import EvaluationPredictions, accuracy, macro_f1, per_class_metrics
from quantization.generic_ptq import build_transformer_int8_bundle
from quantization.int8_static import _select_calibration_indices
from training.data import _load_split_arrays, label_map_for
from training.train import main as train_main
from utils.paths import ARTIFACTS_DIR, HARD_PROCESSED_DIR, HARD_SPLITS_DIR, PROJECT_ROOT, ensure_dir

HARD_BASE = ARTIFACTS_DIR / "hard" / "baselines"
OUT_ROOT = PROJECT_ROOT / "reports" / "research" / "reply4_negative_result" / "tiny_transformer_int8"
SEEDS_DEFAULT = (42, 43, 44, 45, 46)
VARIANTS = ("fp32", "static_ptq", "hybrid_ptq")
NORMAL = "BESS_Normal"
THERMAL = "Thermal_anomaly"


def _ckpt(seed: int) -> Path:
    return HARD_BASE / f"tinytransformer_seed{seed}" / "tinytransformer_bess_best.pt"


def _ensure_ckpt(seed: int, *, skip_train: bool) -> Path:
    path = _ckpt(seed)
    if path.exists():
        return path
    if skip_train:
        raise FileNotFoundError(path)
    ensure_dir(path.parent)
    train_main(
        [
            "--system",
            "bess",
            "--arch",
            "TinyTransformer",
            "--seed",
            str(seed),
            "--processed-dir",
            str(HARD_PROCESSED_DIR),
            "--splits-dir",
            str(HARD_SPLITS_DIR),
            "--artifacts-dir",
            str(path.parent),
        ]
    )
    if not path.exists():
        raise FileNotFoundError(f"training did not write {path}")
    return path


def _eval_variant(predictor, x_test: np.ndarray, y_ids: np.ndarray, classes: tuple[str, ...]) -> dict:
    logits = predictor.run_logits(x_test)
    y_pred = logits.argmax(axis=1).astype(np.int64)
    preds = EvaluationPredictions(
        y_true=y_ids, y_pred=y_pred, label_classes=classes
    )
    rows = per_class_metrics(preds)
    cm = confusion_matrix(y_ids, y_pred, labels=list(range(len(classes))))
    n_idx = classes.index(NORMAL)
    t_idx = classes.index(THERMAL)
    n_sup = max(int(cm[n_idx].sum()), 1)
    t_sup = max(int(cm[t_idx].sum()), 1)
    return {
        "accuracy": accuracy(preds),
        "macro_f1": macro_f1(preds),
        "per_class": [
            {
                "label": classes[r.label_id],
                "f1": float(r.f1),
                "precision": float(r.precision),
                "recall": float(r.recall),
                "support": int(r.support),
            }
            for r in rows
        ],
        "confusion_matrix": cm.astype(int).tolist(),
        "normal_to_thermal": float(cm[n_idx, t_idx] / n_sup),
        "thermal_to_normal": float(cm[t_idx, n_idx] / t_sup),
        "normal_f1": float(rows[n_idx].f1),
        "thermal_f1": float(rows[t_idx].f1),
    }


def run_seed(seed: int, *, skip_train: bool) -> dict:
    ckpt = _ensure_ckpt(seed, skip_train=skip_train)
    x_train, y_train = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TRAIN
    )
    x_test, y_test = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TEST
    )
    label_map = label_map_for(SystemType.BESS)
    y_ids = np.asarray([label_map.to_id(str(s)) for s in y_test], dtype=np.int64)
    calib_idx = _select_calibration_indices(y_train, 30, seed)
    bundle = build_transformer_int8_bundle(
        ckpt, x_calib_raw=x_train[calib_idx], system="bess"
    )
    classes = bundle["fp32"].label_classes
    out: dict = {"seed": seed, "checkpoint": str(ckpt), "variants": {}}
    for key in VARIANTS:
        out["variants"][key] = _eval_variant(bundle[key], x_test, y_ids, classes)
        print(
            f"  seed {seed} {key}: macro_f1="
            f"{out['variants'][key]['macro_f1']:.4f}"
        )
    return out


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def write_outputs(seed_rows: list[dict], out_dir: Path) -> Path:
    ensure_dir(out_dir)
    payload = {"seeds": [r["seed"] for r in seed_rows], "quant_seeds": seed_rows}
    (out_dir / "raw.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Tiny Transformer INT8 on Hard BESS (Reply-4 B1)",
        "",
        "PyTorch fake-quant (Linear + MultiheadAttention). "
        "**Not** ORT QDQ — that path remains CNN-1D-only.",
        "Activation scales calibrated per input regime.",
        "",
        f"**Seeds**: {payload['seeds']}",
        "",
        "## Macro-F1",
        "",
        "| Variant | Macro-F1 (mean ± std) |",
        "|---------|------------------------|",
    ]
    by_var: dict[str, list[float]] = {k: [] for k in VARIANTS}
    for row in seed_rows:
        for k in VARIANTS:
            by_var[k].append(float(row["variants"][k]["macro_f1"]))
    labels = {
        "fp32": "TinyTransformer FP32",
        "static_ptq": "Static input + PTQ",
        "hybrid_ptq": "Grouped-hybrid input + PTQ",
    }
    for k in VARIANTS:
        m, s = _mean_std(by_var[k])
        lines.append(f"| {labels[k]} | **{m:.4f} ± {s:.4f}** |")
    fp32_m, _ = _mean_std(by_var["fp32"])
    st_m, _ = _mean_std(by_var["static_ptq"])
    hy_m, _ = _mean_std(by_var["hybrid_ptq"])
    lines += [
        "",
        f"- hybrid − static = **{hy_m - st_m:+.4f}**",
        f"- hybrid − FP32 = **{hy_m - fp32_m:+.4f}**",
        f"- static − FP32 = **{st_m - fp32_m:+.4f}**",
        "",
        "## Normal / Thermal (mean over seeds)",
        "",
        "| Variant | Normal F1 | Thermal F1 | N→T | T→N |",
        "|---------|----------:|-----------:|----:|----:|",
    ]
    for k in VARIANTS:
        nf = _mean_std([r["variants"][k]["normal_f1"] for r in seed_rows])
        tf = _mean_std([r["variants"][k]["thermal_f1"] for r in seed_rows])
        n2t = _mean_std([r["variants"][k]["normal_to_thermal"] for r in seed_rows])
        t2n = _mean_std([r["variants"][k]["thermal_to_normal"] for r in seed_rows])
        lines.append(
            f"| {labels[k]} | {nf[0]:.3f}±{nf[1]:.3f} | {tf[0]:.3f}±{tf[1]:.3f} | "
            f"{n2t[0]:.3f}±{n2t[1]:.3f} | {t2n[0]:.3f}±{t2n[1]:.3f} |"
        )
    lines += [
        "",
        "## Reading",
        "",
        "- Inspect the seed-level differences before interpreting the average. "
        "A single shared-input failure can drive a large gap between means.",
        "- This PyTorch fake-quant comparison changes the input scale within the Transformer stack. "
        "The CNN ORT QDQ path uses a different quantization stack.",
        "",
    ]
    # seed-42 bar figure
    seed0 = next(r for r in seed_rows if r["seed"] == seed_rows[0]["seed"])
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=140)
    xs = np.arange(len(VARIANTS))
    vals = [seed0["variants"][k]["macro_f1"] for k in VARIANTS]
    ax.bar(xs, vals, color=["#2E86AB", "#F18F01", "#A23B72"])
    ax.set_xticks(xs)
    ax.set_xticklabels([labels[k] for k in VARIANTS], rotation=15, ha="right")
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Tiny Transformer INT8 (seed {seed0['seed']})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig_path = out_dir / f"macro_f1_seed{seed0['seed']}.png"
    fig.savefig(fig_path)
    plt.close(fig)
    lines.append(f"![macro]({fig_path.name})")
    lines.append("")

    report = out_dir / "analysis.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    aggregate = {
        "macro_mean_std": {
            k: {"mean": _mean_std(by_var[k])[0], "std": _mean_std(by_var[k])[1]}
            for k in VARIANTS
        },
        "hybrid_minus_static": hy_m - st_m,
        "n_seeds": len(seed_rows),
    }
    (out_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    ensure_dir(OUT_ROOT)
    rows = []
    for seed in args.seeds:
        print(f"=== TinyTransformer INT8 seed {seed} ===")
        rows.append(run_seed(seed, skip_train=args.skip_train))
        (OUT_ROOT / f"seed_{seed}.json").write_text(
            json.dumps(rows[-1], indent=2), encoding="utf-8"
        )
    report = write_outputs(rows, OUT_ROOT)
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
