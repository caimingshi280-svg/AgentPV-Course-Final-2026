"""Reply-4 Phase A3/A4: input-code intervention + channel relevance.

Controlled comparison on Hard BESS (default seed 42):

* **A4**: same CNN PTQ weights/activations; only the *input* quantizer
  changes (shared MinMax static vs grouped hybrid). Report unique-code
  occupancy, argmax agreement, and ``codes changed but class unchanged``.
* **A3**: permute restored (sensitive) channels on FP32 logits for
  Normal vs Thermal windows — does those channels matter for the
  confused pair?

Usage (repo root)::

    python scripts/analyze_reply4_prediction_channel.py
    python scripts/analyze_reply4_prediction_channel.py --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from api.schemas import SplitName, SystemType
from models.factory import build_classifier
from quantization.hybrid_grouped import (
    QMAX,
    GroupedScales,
    apply_grouped_quant,
    apply_window_offset,
    build_hybrid_predictor,
    calibrate_grouped_scales,
    collect_activation_scales,
    collect_weight_scales,
    fake_quant_numpy,
    fake_quant_torch,
    load_hybrid_groups,
    minmax_scale,
)
from training.data import FeatureStats, _load_split_arrays, label_map_for
from utils.paths import (
    ARTIFACTS_DIR,
    HARD_PROCESSED_DIR,
    HARD_SPLITS_DIR,
    PROJECT_ROOT,
    ensure_dir,
)

HARD_ARTIFACTS_DIR = ARTIFACTS_DIR / "hard"
OUT_DIR = PROJECT_ROOT / "reports" / "research" / "reply4_negative_result"
LABEL_MAP = label_map_for(SystemType.BESS)
NORMAL_ID = LABEL_MAP.classes.index("BESS_Normal")
THERMAL_ID = LABEL_MAP.classes.index("Thermal_anomaly")


def _to_ids(y: np.ndarray) -> np.ndarray:
    return np.asarray([LABEL_MAP.to_id(str(v)) for v in y], dtype=np.int64)


def _ckpt_path(seed: int) -> Path:
    if seed == 42:
        return HARD_ARTIFACTS_DIR / "cnn1d_bess_best.pt"
    return HARD_ARTIFACTS_DIR / f"seed_{seed}" / "cnn1d_bess_best.pt"


def _occupied_bins(x: np.ndarray, scale: np.ndarray | float) -> np.ndarray:
    """Per-channel unique INT8 codes over flattened N,T."""

    s = np.maximum(np.asarray(scale, dtype=np.float64), 1e-12)
    if np.ndim(s) == 0:
        s = np.full(x.shape[-1], float(s), dtype=np.float64)
    out = np.zeros(x.shape[-1], dtype=np.int64)
    for c in range(x.shape[-1]):
        q = np.clip(np.round(x[:, :, c] / s[c]), -QMAX, QMAX)
        out[c] = int(np.unique(q).size)
    return out


def _static_scales(x_std: np.ndarray) -> np.ndarray:
    """Shared MinMax scale on all channels (static per-tensor input)."""

    shared = minmax_scale(x_std)
    return np.full(x_std.shape[-1], shared, dtype=np.float32)


def _apply_static_quant(x_std: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return fake_quant_numpy(x_std, scales.reshape(1, 1, -1))


def _ptq_forward(
    model: nn.Module,
    x_std_q: torch.Tensor,
    w_scales: dict[str, torch.Tensor],
    act_scales: dict[str, torch.Tensor],
) -> torch.Tensor:
    if not hasattr(model, "feature_extractor"):
        return model(x_std_q)
    x = x_std_q.transpose(1, 2)
    for name, mod in model.feature_extractor.named_children():
        qual = f"feature_extractor.{name}"
        if isinstance(mod, nn.Conv1d):
            w = fake_quant_torch(mod.weight, w_scales[qual])
            x = F.conv1d(x, w, mod.bias, stride=mod.stride, padding=mod.padding)
            if qual in act_scales:
                x = fake_quant_torch(x, act_scales[qual])
        else:
            x = mod(x)
    linear_names = [
        name for name, mod in model.classifier.named_children() if isinstance(mod, nn.Linear)
    ]
    last_linear = linear_names[-1] if linear_names else None
    for name, mod in model.classifier.named_children():
        qual = f"classifier.{name}"
        if isinstance(mod, nn.Linear):
            w = fake_quant_torch(mod.weight, w_scales[qual])
            x = F.linear(x, w, mod.bias)
            if name != last_linear and qual in act_scales:
                x = fake_quant_torch(x, act_scales[qual])
        else:
            x = mod(x)
    return x


def _batched_logits_fp32(
    model: nn.Module,
    x_std_q: np.ndarray,
    *,
    batch: int = 256,
) -> np.ndarray:
    """FP32 CNN forward — isolates the input quantizer only."""

    outs: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, x_std_q.shape[0], batch):
            t = torch.from_numpy(x_std_q[i : i + batch].astype(np.float32, copy=False))
            logits = model(t)
            outs.append(logits.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(outs, axis=0)


def run_a4(seed: int, *, checkpoint_path: Path | None = None) -> dict:
    ckpt = checkpoint_path if checkpoint_path is not None else _ckpt_path(seed)
    groups = load_hybrid_groups()
    names = list(groups.feature_names("bess"))
    sens = list(groups.sensitive_idx("bess"))

    x_train, _ = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TRAIN
    )
    x_test, y_test = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TEST
    )
    y_test = _to_ids(y_test)

    # FP32 CNN + FeatureStats from checkpoint (no weight/act PTQ), so the
    # only difference between arms is the input fake-quantizer.
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    stats = FeatureStats.from_dict(payload["feature_stats"])
    model = build_classifier(
        str(payload.get("model_arch", "CNN1D")),
        in_channels=int(payload.get("in_channels", 8)),
        n_classes=int(payload["n_classes"]),
        dropout=float(payload.get("dropout", 0.30)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    z_calib = stats.apply(np.asarray(x_train, dtype=np.float32))
    z_test = stats.apply(np.asarray(x_test, dtype=np.float32))

    static_scale = _static_scales(z_calib)
    grouped = calibrate_grouped_scales(z_calib, groups, "bess")

    # Occupancy on *test* residuals / values
    residual_test, _ = apply_window_offset(z_test, grouped.offset_idx)
    bins_static = _occupied_bins(z_test, static_scale)
    bins_hybrid = _occupied_bins(residual_test, grouped.scale)

    x_static_q = _apply_static_quant(z_test, static_scale)
    x_hybrid_q = apply_grouped_quant(z_test, grouped)

    # Per-window sensitive-channel code identity (on residual for hybrid,
    # raw z for static — matches how each quantizer spends codes).
    def _codes(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
        s = np.maximum(scale.reshape(1, 1, -1), 1e-12)
        return np.clip(np.round(x / s), -QMAX, QMAX).astype(np.int16)

    codes_static = _codes(z_test, static_scale)
    codes_hybrid = _codes(residual_test, grouped.scale)
    # Sensitive channels: whether any timestep code differs
    sens_code_diff = np.any(
        codes_static[:, :, sens] != codes_hybrid[:, :, sens], axis=(1, 2)
    )

    logits_fp32 = _batched_logits_fp32(model, z_test)
    logits_static = _batched_logits_fp32(model, x_static_q)
    logits_hybrid = _batched_logits_fp32(model, x_hybrid_q)
    pred_fp32 = logits_fp32.argmax(axis=1)
    pred_static = logits_static.argmax(axis=1)
    pred_hybrid = logits_hybrid.argmax(axis=1)
    pred_same = pred_static == pred_hybrid
    logit_l2 = np.linalg.norm(logits_static - logits_hybrid, axis=1)
    correct_fp32 = pred_fp32 == y_test

    n = int(y_test.shape[0])
    code_diff_class_same = int(np.sum(sens_code_diff & pred_same))
    code_diff_class_diff = int(np.sum(sens_code_diff & ~pred_same))
    code_same = int(np.sum(~sens_code_diff))

    correct_static = pred_static == y_test
    correct_hybrid = pred_hybrid == y_test
    flip = ~pred_same
    flip_help = int(np.sum(flip & ~correct_static & correct_hybrid))
    flip_hurt = int(np.sum(flip & correct_static & ~correct_hybrid))
    flip_both_wrong = int(np.sum(flip & ~correct_static & ~correct_hybrid))
    flip_n = int(flip.sum())

    # Restrict to true Normal/Thermal
    nt_mask = (y_test == NORMAL_ID) | (y_test == THERMAL_ID)
    nt_code_diff = sens_code_diff[nt_mask]
    nt_pred_same = pred_same[nt_mask]
    nt_flip = ~pred_same[nt_mask]
    nt_correct_static = correct_static[nt_mask]
    nt_correct_hybrid = correct_hybrid[nt_mask]

    result = {
        "seed": seed,
        "n_test": n,
        "feature_names": names,
        "sensitive": [names[i] for i in sens],
        "unique_codes_static": {names[i]: int(bins_static[i]) for i in range(len(names))},
        "unique_codes_hybrid": {names[i]: int(bins_hybrid[i]) for i in range(len(names))},
        "pred_agreement": float(pred_same.mean()),
        "acc_fp32_no_input_quant": float(correct_fp32.mean()),
        "acc_static_input": float(correct_static.mean()),
        "acc_hybrid_input": float(correct_hybrid.mean()),
        "mean_logit_l2": float(logit_l2.mean()),
        "median_logit_l2": float(np.median(logit_l2)),
        "sensitive_code_diff_rate": float(sens_code_diff.mean()),
        "among_code_diff": {
            "n": int(sens_code_diff.sum()),
            "class_unchanged": code_diff_class_same,
            "class_changed": code_diff_class_diff,
            "class_unchanged_rate": float(
                code_diff_class_same / max(int(sens_code_diff.sum()), 1)
            ),
        },
        "flips": {
            "n": flip_n,
            "help": flip_help,
            "hurt": flip_hurt,
            "both_wrong": flip_both_wrong,
            "net_correct_delta": flip_help - flip_hurt,
        },
        "sensitive_codes_identical_windows": code_same,
        "normal_thermal_subset": {
            "n": int(nt_mask.sum()),
            "sensitive_code_diff_rate": float(nt_code_diff.mean()) if nt_mask.any() else 0.0,
            "pred_agreement": float(nt_pred_same.mean()) if nt_mask.any() else 0.0,
            "among_code_diff_class_unchanged_rate": float(
                np.mean(nt_pred_same[nt_code_diff]) if nt_code_diff.any() else 1.0
            ),
            "acc_static_input": float(nt_correct_static.mean()) if nt_mask.any() else 0.0,
            "acc_hybrid_input": float(nt_correct_hybrid.mean()) if nt_mask.any() else 0.0,
            "flip_help": int(np.sum(nt_flip & ~nt_correct_static & nt_correct_hybrid)),
            "flip_hurt": int(np.sum(nt_flip & nt_correct_static & ~nt_correct_hybrid)),
        },
        "macro_note": (
            "FP32 weights/activations; only the input fake-quantizer "
            "differs (static shared MinMax vs grouped hybrid)."
        ),
    }
    return result


def run_a3(seed: int, *, n_repeats: int = 5) -> dict:
    """Channel permutation drop in |logit_N - logit_T| on NT windows (FP32)."""

    ckpt = _ckpt_path(seed)
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    stats = FeatureStats.from_dict(payload["feature_stats"])
    groups = load_hybrid_groups()
    names = list(groups.feature_names("bess"))

    x_test, y_test = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TEST
    )
    y_test = _to_ids(y_test)
    z = stats.apply(np.asarray(x_test, dtype=np.float32))
    nt = (y_test == NORMAL_ID) | (y_test == THERMAL_ID)
    z_nt = z[nt]
    y_nt = y_test[nt]

    model = build_classifier(
        str(payload.get("model_arch", "CNN1D")),
        in_channels=int(payload.get("in_channels", 8)),
        n_classes=int(payload["n_classes"]),
        dropout=float(payload.get("dropout", 0.30)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    def _margin(x: np.ndarray) -> float:
        with torch.inference_mode():
            logits = model(torch.from_numpy(x.astype(np.float32, copy=False)))
            # signed margin toward true class vs the other of {N,T}
            true = torch.from_numpy(y_nt.astype(np.int64))
            other = torch.where(
                true == NORMAL_ID,
                torch.full_like(true, THERMAL_ID),
                torch.full_like(true, NORMAL_ID),
            )
            m = logits.gather(1, true[:, None]) - logits.gather(1, other[:, None])
            return float(m.mean().cpu())

    base = _margin(z_nt)
    rng = np.random.default_rng(seed)
    drops: dict[str, float] = {}
    for c, name in enumerate(names):
        vals = []
        for _ in range(n_repeats):
            zp = z_nt.copy()
            perm = rng.permutation(zp.shape[0])
            zp[:, :, c] = zp[perm, :, c]
            vals.append(base - _margin(zp))
        drops[name] = float(np.mean(vals))

    sensitive = [names[i] for i in groups.sensitive_idx("bess")]
    standard = [names[i] for i in groups.standard_idx("bess")]
    return {
        "seed": seed,
        "n_nt_windows": int(nt.sum()),
        "base_mean_margin": base,
        "margin_drop_by_channel": drops,
        "sensitive_mean_drop": float(np.mean([drops[n] for n in sensitive])),
        "standard_mean_drop": float(np.mean([drops[n] for n in standard])),
        "sensitive": sensitive,
        "standard": standard,
        "note": (
            "Positive drop ⇒ permuting the channel reduces Normal-vs-Thermal "
            "logit margin (channel is useful for that pair)."
        ),
    }


def write_occupancy_figure(a4: dict, out_dir: Path) -> Path:
    names = a4["feature_names"]
    sens = set(a4["sensitive"])
    static = [a4["unique_codes_static"][n] for n in names]
    hybrid = [a4["unique_codes_hybrid"][n] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=140)
    ax.bar(x - 0.2, static, 0.4, label="Static shared MinMax")
    ax.bar(x + 0.2, hybrid, 0.4, label="Grouped hybrid")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{'*' if n in sens else ''}{n}" for n in names], rotation=30, ha="right"
    )
    ax.set_ylabel("Unique INT8 codes on test set")
    ax.set_title(f"Input-code occupancy (seed {a4['seed']}; * = sensitive)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    path = out_dir / f"input_occupancy_static_vs_hybrid_seed{a4['seed']}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_a3_figure(a3: dict, out_dir: Path) -> Path:
    names = list(a3["margin_drop_by_channel"].keys())
    vals = [a3["margin_drop_by_channel"][n] for n in names]
    colors = [
        "#A23B72" if n in a3["sensitive"] else "#2E86AB" for n in names
    ]
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=140)
    ax.bar(range(len(names)), vals, color=colors)
    ax.axhline(0.0, color="#6E6E6E", linewidth=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Drop in mean N↔T logit margin")
    ax.set_title(
        f"FP32 channel permutation (seed {a3['seed']}; plum=sensitive)"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    path = out_dir / f"channel_margin_drop_nt_seed{a3['seed']}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_markdown(a3: dict, a4: dict, figs: dict[str, Path], out_dir: Path) -> Path:
    lines: list[str] = []
    lines.append("# Reply-4 Phase A3/A4 — Channel relevance & prediction-level intervention")
    lines.append("")
    lines.append(
        f"**Seed**: {a4['seed']} (Hard BESS test). "
        "FP32 CNN; only the *input* fake-quantizer changes "
        "(avoids mismatched activation-scale confound)."
    )
    lines.append("")
    lines.append("## A4 — Restoring codes vs changing predictions")
    lines.append("")
    lines.append("### Unique INT8 codes (test set)")
    lines.append("")
    lines.append("| Channel | Static shared MinMax | Grouped hybrid |")
    lines.append("|---------|----------------------|----------------|")
    for name in a4["feature_names"]:
        mark = " *" if name in a4["sensitive"] else ""
        lines.append(
            f"| {name}{mark} | {a4['unique_codes_static'][name]} | "
            f"{a4['unique_codes_hybrid'][name]} |"
        )
    lines.append("")
    lines.append(f"![occupancy]({figs['occupancy'].name})")
    lines.append("")
    lines.append("### Prediction agreement and flip quality")
    lines.append("")
    lines.append(f"- Argmax agreement (static input vs hybrid input): **{a4['pred_agreement']:.3f}**")
    lines.append(
        f"- Accuracy (FP32 CNN): no input quant **{a4['acc_fp32_no_input_quant']:.3f}**; "
        f"static-input **{a4['acc_static_input']:.3f}**; "
        f"hybrid-input **{a4['acc_hybrid_input']:.3f}**"
    )
    lines.append(
        f"- Mean / median logit L2: **{a4['mean_logit_l2']:.4f}** / **{a4['median_logit_l2']:.4f}**"
    )
    lines.append(
        f"- Windows with any sensitive-channel code difference: "
        f"**{a4['sensitive_code_diff_rate']:.3f}**"
    )
    ac = a4["among_code_diff"]
    lines.append(
        f"- Among those, class **unchanged**: **{ac['class_unchanged_rate']:.3f}** "
        f"({ac['class_unchanged']}/{ac['n']})"
    )
    fl = a4["flips"]
    lines.append(
        f"- Among flips (n={fl['n']}): help={fl['help']}, hurt={fl['hurt']}, "
        f"both wrong={fl['both_wrong']}; **net correct Δ={fl['net_correct_delta']}**"
    )
    nt = a4["normal_thermal_subset"]
    lines.append("")
    lines.append("### Normal ∪ Thermal subset")
    lines.append("")
    lines.append(f"- N={nt['n']}; sensitive code-diff rate={nt['sensitive_code_diff_rate']:.3f}")
    lines.append(f"- Pred agreement={nt['pred_agreement']:.3f}")
    lines.append(
        f"- Acc static-input={nt['acc_static_input']:.3f}; "
        f"hybrid-input={nt['acc_hybrid_input']:.3f}"
    )
    lines.append(
        f"- Flips on NT: help={nt['flip_help']}, hurt={nt['flip_hurt']}"
    )
    lines.append("")
    lines.append(
        "**Reading**: a shared MinMax on all input channels collapses ACC "
        f"({a4['acc_static_input']:.2f}); grouped hybrid restores it toward FP32 "
        f"({a4['acc_hybrid_input']:.2f} vs {a4['acc_fp32_no_input_quant']:.2f}). "
        "Use the Normal∪Thermal subset and flip counts above to see how this "
        "checkpoint responds. The *input-only* probe holds weights and activations at FP32. "
        "In the separate full-quantizer comparison, ORT static is close to FP32 in Macro-F1."
    )
    lines.append("")
    lines.append("## A3 — Do restored channels matter for Normal↔Thermal?")
    lines.append("")
    lines.append(
        f"FP32 permutation test on N={a3['n_nt_windows']} Normal/Thermal windows; "
        f"base mean margin={a3['base_mean_margin']:.4f}."
    )
    lines.append("")
    lines.append("| Channel | Margin drop (permute) | Group |")
    lines.append("|---------|-----------------------|-------|")
    for name, drop in sorted(
        a3["margin_drop_by_channel"].items(), key=lambda kv: -kv[1]
    ):
        group = "sensitive" if name in a3["sensitive"] else "standard"
        lines.append(f"| {name} | {drop:.4f} | {group} |")
    lines.append("")
    lines.append(
        f"- Mean drop sensitive: **{a3['sensitive_mean_drop']:.4f}**; "
        f"standard: **{a3['standard_mean_drop']:.4f}**"
    )
    lines.append("")
    lines.append(f"![margin drop]({figs['a3'].name})")
    lines.append("")
    lines.append(
        "**Reading**: mean margin drop is **lower** for sensitive channels than "
        "for standard ones; `sigma_V` is near zero. The channels hybrid restores "
        "are not the main Normal↔Thermal cues (temperature / terminal voltage "
        "have larger drops for the reported seed). See the five-seed probe for sensitivity "
        "across checkpoints."
    )
    lines.append("")

    path = out_dir / "prediction_channel_analysis.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "prediction_channel_a3.json").write_text(
        json.dumps(a3, indent=2), encoding="utf-8"
    )
    (out_dir / "prediction_channel_a4.json").write_text(
        json.dumps(a4, indent=2), encoding="utf-8"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--seed", type=int, default=42)
    seed_options.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    ensure_dir(OUT_DIR)

    if args.all_seeds:
        rows = []
        for seed in range(42, 47):
            rows.append({
                "seed": seed,
                "channel_permutation": run_a3(seed),
                "input_quantization": run_a4(seed),
            })
        output = OUT_DIR / "five_seed_input_probe.json"
        output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {output}")
        return

    a4 = run_a4(args.seed)
    a3 = run_a3(args.seed)
    figs = {
        "occupancy": write_occupancy_figure(a4, OUT_DIR),
        "a3": write_a3_figure(a3, OUT_DIR),
    }
    report = write_markdown(a3, a4, figs, OUT_DIR)
    print(f"Wrote {report}")
    print(
        f"A4 pred_agreement={a4['pred_agreement']:.3f} "
        f"code_diff_class_unchanged={a4['among_code_diff']['class_unchanged_rate']:.3f}"
    )
    print(
        f"A3 sensitive_drop={a3['sensitive_mean_drop']:.4f} "
        f"standard_drop={a3['standard_mean_drop']:.4f}"
    )


if __name__ == "__main__":
    main()
