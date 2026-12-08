"""Phase 2 orchestration: Hard BESS quantization ablations + baselines.

Usage (repo root)::

    python -m evaluation.phase2
    python -m evaluation.phase2 --seeds 42
    python -m evaluation.phase2 --skip-train

Does not retune ``configs/hard_protocol.yaml`` or ``configs/hybrid_groups.yaml``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationMethod

from api.schemas import SplitName, SystemType
from evaluation.baselines import fit_hist_gbdt, fit_random_forest
from evaluation.pytorch_runner import PyTorchClassifier
from evaluation.runner import evaluate_onnx, evaluate_predictor
from quantization.channel_analysis import write_failure_figures
from quantization.hybrid_grouped import (
    build_hybrid_predictor,
    load_hybrid_groups,
    packed_int8_nbytes,
)
from quantization.int8_static import (
    _select_calibration_indices,
    quantize_to_int8_static,
)
from quantization.onnx_export import export_checkpoint
from training.data import FeatureStats, _load_split_arrays, label_map_for
from training.train import main as train_main
from utils.logging_config import get_logger
from utils.paths import HARD_PROCESSED_DIR, HARD_SPLITS_DIR, PROJECT_ROOT, ensure_dir

log = get_logger(__name__)

HARD_ARTIFACTS = PROJECT_ROOT / "quantization" / "artifacts" / "hard"
REPORTS = PROJECT_ROOT / "reports" / "research"
SEEDS_DEFAULT = (42, 43, 44, 45, 46)


def _ckpt_dir(seed: int) -> Path:
    if seed == 42:
        return HARD_ARTIFACTS
    return HARD_ARTIFACTS / f"seed_{seed}"


def _ensure_cnn_ckpt(seed: int, *, skip_train: bool) -> Path:
    ckpt = _ckpt_dir(seed) / "cnn1d_bess_best.pt"
    if ckpt.exists():
        return ckpt
    if skip_train:
        raise FileNotFoundError(f"missing checkpoint {ckpt} and --skip-train set")
    train_main(
        [
            "--system",
            "bess",
            "--arch",
            "CNN1D",
            "--seed",
            str(seed),
            "--processed-dir",
            str(HARD_PROCESSED_DIR),
            "--splits-dir",
            str(HARD_SPLITS_DIR),
            "--artifacts-dir",
            str(_ckpt_dir(seed)),
        ]
    )
    if not ckpt.exists():
        raise FileNotFoundError(f"training did not write {ckpt}")
    return ckpt


def _ensure_arch_ckpt(arch: str, seed: int, *, skip_train: bool) -> Path:
    slug = "cnn1d" if arch == "CNN1D" else arch.lower()
    directory = HARD_ARTIFACTS / "baselines"
    artifacts_dir = directory / f"{slug}_seed{seed}"
    produced = artifacts_dir / f"{slug}_bess_best.pt"
    if produced.exists():
        return produced
    if skip_train:
        raise FileNotFoundError(produced)
    train_main(
        [
            "--system",
            "bess",
            "--arch",
            arch,
            "--seed",
            str(seed),
            "--processed-dir",
            str(HARD_PROCESSED_DIR),
            "--splits-dir",
            str(HARD_SPLITS_DIR),
            "--artifacts-dir",
            str(artifacts_dir),
        ]
    )
    return produced


def _quantize(
    fp32: Path,
    int8: Path,
    *,
    calib: CalibrationMethod,
    per_channel: bool,
    scheme: str,
) -> None:
    if int8.exists():
        return
    quantize_to_int8_static(
        fp32_onnx_path=fp32,
        int8_onnx_path=int8,
        system_type=SystemType.BESS,
        processed_dir=HARD_PROCESSED_DIR,
        splits_dir=HARD_SPLITS_DIR,
        calibration_method=calib,
        per_channel=per_channel,
        extra_metadata={"agentpv.quant_scheme": scheme},
    )


def _eval_onnx(path: Path, variant: str, out_dir: Path, n_latency: int):
    return evaluate_onnx(
        onnx_path=path,
        system_type=SystemType.BESS,
        variant_name=variant,
        out_dir=out_dir,
        split=SplitName.TEST,
        processed_dir=HARD_PROCESSED_DIR,
        splits_dir=HARD_SPLITS_DIR,
        n_latency_runs=n_latency,
    )


def _macro_f1(art) -> float:
    return float(art.classification_report.macro_f1)


def _p95(art) -> float:
    return float(art.latency.p95_ms)


def _mib(art) -> float:
    return float(art.model_size.mib)


def run_quant_seed(seed: int, *, skip_train: bool, n_latency: int, report_dir: Path = REPORTS) -> dict:
    ckpt = _ensure_cnn_ckpt(seed, skip_train=skip_train)
    out_root = report_dir / "bess" / f"seed_{seed}"
    ensure_dir(out_root)
    fp32_onnx = _ckpt_dir(seed) / "cnn1d_bess.onnx"
    if not fp32_onnx.exists():
        export_checkpoint(checkpoint_path=ckpt, output_path=fp32_onnx)

    rows: dict[str, dict] = {}

    fp32_art = evaluate_predictor(
        predictor=PyTorchClassifier(ckpt),
        model_path=ckpt,
        system_type=SystemType.BESS,
        variant_name="pytorch_fp32",
        out_dir=out_root / "pytorch_fp32",
        split=SplitName.TEST,
        processed_dir=HARD_PROCESSED_DIR,
        splits_dir=HARD_SPLITS_DIR,
        n_latency_runs=n_latency,
    )
    rows["fp32"] = {
        "macro_f1": _macro_f1(fp32_art),
        "p95_ms": _p95(fp32_art),
        "size_mib": _mib(fp32_art),
    }

    variants = [
        (
            "static",
            CalibrationMethod.MinMax,
            False,
            "int8_minmax_pertensor",
            "cnn1d_bess_int8_static.onnx",
        ),
        (
            "entropy",
            CalibrationMethod.Entropy,
            False,
            "int8_entropy_pertensor",
            "cnn1d_bess_int8_entropy.onnx",
        ),
        (
            "perchannel",
            CalibrationMethod.MinMax,
            True,
            "int8_minmax_perchannel",
            "cnn1d_bess_int8_perchannel.onnx",
        ),
    ]
    for key, calib, per_ch, scheme, fname in variants:
        int8_path = _ckpt_dir(seed) / fname
        _quantize(fp32_onnx, int8_path, calib=calib, per_channel=per_ch, scheme=scheme)
        art = _eval_onnx(int8_path, f"onnx_int8_{key}", out_root / f"onnx_int8_{key}", n_latency)
        rows[key] = {
            "macro_f1": _macro_f1(art),
            "p95_ms": _p95(art),
            "size_mib": _mib(art),
        }

    x_train, y_train = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TRAIN
    )
    calib_idx = _select_calibration_indices(y_train, 30, seed)
    hybrid = build_hybrid_predictor(
        ckpt,
        x_calib_raw=x_train[calib_idx],
        groups=load_hybrid_groups(),
        system="bess",
    )
    hybrid_proxy = _ckpt_dir(seed) / "cnn1d_bess_hybrid_proxy.bin"
    nbytes = packed_int8_nbytes(hybrid._model, n_input_scales=8)
    hybrid_proxy.write_bytes(b"\0" * nbytes)
    hybrid_art = evaluate_predictor(
        predictor=hybrid,
        model_path=hybrid_proxy,
        system_type=SystemType.BESS,
        variant_name="grouped_hybrid_int8",
        out_dir=out_root / "grouped_hybrid_int8",
        split=SplitName.TEST,
        processed_dir=HARD_PROCESSED_DIR,
        splits_dir=HARD_SPLITS_DIR,
        n_latency_runs=n_latency,
    )
    rows["hybrid"] = {
        "macro_f1": _macro_f1(hybrid_art),
        "p95_ms": _p95(hybrid_art),
        "size_mib": _mib(hybrid_art),
        "input_scales": hybrid.grouped.to_dict(),
    }
    return {"seed": seed, "variants": rows}


def run_baselines(seed: int, *, skip_train: bool, n_latency: int, report_dir: Path = REPORTS) -> dict:
    x_train, y_train_str = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TRAIN
    )
    stats = FeatureStats.fit(x_train)
    label_map = label_map_for(SystemType.BESS)
    y_ids = np.array([label_map.to_id(str(s)) for s in y_train_str.tolist()], dtype=np.int64)
    base_dir = HARD_ARTIFACTS / "baselines"
    ensure_dir(base_dir)
    out_root = report_dir / "bess" / "baselines"
    rows: dict[str, dict] = {}

    rf_path = base_dir / f"rf_bess_seed{seed}.joblib"
    rf = fit_random_forest(
        x_train,
        y_ids,
        stats=stats,
        system_type=SystemType.BESS,
        label_map=label_map,
        artefact_path=rf_path,
        seed=seed,
    )
    rf_art = evaluate_predictor(
        predictor=rf,
        model_path=rf_path,
        system_type=SystemType.BESS,
        variant_name="random_forest",
        out_dir=out_root / "random_forest",
        split=SplitName.TEST,
        processed_dir=HARD_PROCESSED_DIR,
        splits_dir=HARD_SPLITS_DIR,
        n_latency_runs=max(50, n_latency // 5),
    )
    rows["random_forest"] = {"macro_f1": _macro_f1(rf_art), "p95_ms": _p95(rf_art), "size_mib": _mib(rf_art)}

    hgb_path = base_dir / f"hgb_bess_seed{seed}.joblib"
    hgb = fit_hist_gbdt(
        x_train,
        y_ids,
        stats=stats,
        system_type=SystemType.BESS,
        label_map=label_map,
        artefact_path=hgb_path,
        seed=seed,
    )
    hgb_art = evaluate_predictor(
        predictor=hgb,
        model_path=hgb_path,
        system_type=SystemType.BESS,
        variant_name="hist_gbdt",
        out_dir=out_root / "hist_gbdt",
        split=SplitName.TEST,
        processed_dir=HARD_PROCESSED_DIR,
        splits_dir=HARD_SPLITS_DIR,
        n_latency_runs=max(50, n_latency // 5),
    )
    rows["hist_gbdt"] = {"macro_f1": _macro_f1(hgb_art), "p95_ms": _p95(hgb_art), "size_mib": _mib(hgb_art)}

    for arch, key in (("LSTM", "lstm"), ("TinyTransformer", "tiny_transformer")):
        ckpt = _ensure_arch_ckpt(arch, seed, skip_train=skip_train)
        art = evaluate_predictor(
            predictor=PyTorchClassifier(ckpt),
            model_path=ckpt,
            system_type=SystemType.BESS,
            variant_name=key,
            out_dir=out_root / key,
            split=SplitName.TEST,
            processed_dir=HARD_PROCESSED_DIR,
            splits_dir=HARD_SPLITS_DIR,
            n_latency_runs=n_latency,
        )
        rows[key] = {"macro_f1": _macro_f1(art), "p95_ms": _p95(art), "size_mib": _mib(art)}
    return rows


def run_failure_analysis(report_dir: Path = REPORTS) -> dict[str, str]:
    groups = load_hybrid_groups()
    x_train, y_train = _load_split_arrays(
        HARD_PROCESSED_DIR, HARD_SPLITS_DIR, SystemType.BESS, SplitName.TRAIN
    )
    stats = FeatureStats.fit(x_train)
    paths = write_failure_figures(
        x_std=stats.apply(x_train),
        y=y_train,
        stats=stats,
        groups=groups,
        system="bess",
        out_dir=report_dir / "figures",
    )
    return {k: str(v) for k, v in paths.items()}


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def write_phase2_markdown(payload: dict, path: Path) -> None:
    groups = load_hybrid_groups()
    lines = [
        "# Phase 2 / A2–A3 — grouped hybrid INT8 on Hard BESS",
        "",
        "**日期**：2026-10-26  ",
        "**Hard 协议**：`agentpv-hard-v1`（冻结，见 Phase 1）  ",
        f"**分组协议**：`{groups.protocol_id}` SHA-256 `{groups.sha256[:12]}…`  ",
        f"**种子**：{payload['seeds']}  ",
        "",
        "> 分组 YAML 在看任何量化数字之前锁定。达不到 A2 的 0.90 就如实报升幅，不改主张、不改 Hard。",
        "",
        "## 1. 量化消融（CNN-1D，Hard BESS test）",
        "",
        "| Variant | Macro-F1 mean±std | p95 ms (seed 42) | Size MiB (seed 42) |",
        "|---------|-------------------:|-----------------:|-------------------:|",
    ]
    seed_rows = payload["quant_seeds"]
    order = [
        ("fp32", "CNN-1D FP32"),
        ("static", "static per-tensor INT8 (MinMax)"),
        ("entropy", "Entropy/KL INT8"),
        ("perchannel", "pure per-channel INT8"),
        ("hybrid", "**grouped hybrid INT8 (ours)**"),
    ]
    seed0 = seed_rows[0]["variants"] if seed_rows else {}
    by_var: dict[str, list[float]] = {k: [] for k, _ in order}
    for row in seed_rows:
        for k, _ in order:
            by_var[k].append(float(row["variants"][k]["macro_f1"]))
    for k, label in order:
        mean, std = _mean_std(by_var[k])
        p95 = float(seed0.get(k, {}).get("p95_ms", float("nan")))
        size = float(seed0.get(k, {}).get("size_mib", float("nan")))
        lines.append(
            f"| {label} | **{mean:.4f} ± {std:.4f}** | {p95:.3f} | {size:.4f} |"
        )
    fp32_m, _ = _mean_std(by_var["fp32"])
    static_m, _ = _mean_std(by_var["static"])
    hybrid_m, _ = _mean_std(by_var["hybrid"])
    a2_ge_90 = hybrid_m >= 0.90
    a2_above = hybrid_m > static_m + 0.01
    lines += [
        "",
        f"- A2 恢复 ≥0.90：{'✅' if a2_ge_90 else '❌'}（hybrid mean = {hybrid_m:.4f}，FP32 ceiling = {fp32_m:.4f}）",
        f"- A2 明显高于 static：{'✅' if a2_above else '❌'}（static mean = {static_m:.4f}，Δ = {hybrid_m - static_m:+.4f}）",
        "- 达不到 0.90 时：主文报真实升幅与边界，不改主张。",
        "",
        "## 2. 诊断基线（Hard BESS FP32 / sklearn，seed 42）",
        "",
        "| Model | Macro-F1 | p95 ms | Size MiB |",
        "|-------|---------:|-------:|---------:|",
    ]
    pretty = {
        "random_forest": "Random Forest (flatten 60×8)",
        "hist_gbdt": "HistGBDT (sklearn; XGBoost 未 pin)",
        "lstm": "LSTM-1L hidden=64",
        "tiny_transformer": "Tiny Transformer d=32",
        "fp32": "CNN-1D (from ablation)",
    }
    base = payload.get("baselines", {})
    if "fp32" in seed0:
        base = {"cnn1d_fp32": seed0["fp32"], **base}
        pretty["cnn1d_fp32"] = "CNN-1D FP32"
    for k, v in base.items():
        lines.append(
            f"| {pretty.get(k, k)} | {v['macro_f1']:.4f} | {v['p95_ms']:.3f} | {v['size_mib']:.4f} |"
        )
    lines += [
        "",
        "## 3. 失败分析图",
        "",
        "图已写出：" if payload.get("figures") else "图未写出。",
    ]
    for key, p in (payload.get("figures") or {}).items():
        rel = p.replace("\\", "/")
        if "reports/research/" in rel:
            rel = rel.split("reports/research/", 1)[1]
        lines.append(f"- `{key}`: `{rel}`")
        if rel.endswith(".png"):
            lines.append("")
            lines.append(f"![{key}]({rel})")
    lines += [
        "",
        "## 4. 给老师的 3–5 行",
        "",
        "```",
        "Phase 2 (2026-10-26):",
        f"- Done: locked hybrid groups; Hard BESS CNN INT8 ablation "
        f"(static / entropy / per-channel / grouped hybrid), seeds {payload['seeds']}; failure plots.",
        f"- Key number: hybrid Macro-F1 {hybrid_m:.3f} vs static {static_m:.3f} "
        f"(FP32 {fp32_m:.3f}). A2 ≥0.90: {'yes' if a2_ge_90 else 'no'}; above static: {'yes' if a2_above else 'no'}.",
        "- Blocked: none.",
        "Next: Phase 3 Pi measurements or drop Hardware-Aware from the title.",
        "```",
        "",
        "## 5. 复现",
        "",
        "```bash",
        "python -m evaluation.phase2",
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="agentpv-phase2")
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--n-latency-runs", type=int, default=200)
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--output-dir", type=Path, default=REPORTS, help="Directory for generated reports.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    report_dir = args.output_dir
    ensure_dir(report_dir)
    groups = load_hybrid_groups()
    log.info(
        "phase2_start",
        extra={"seeds": list(seeds), "hybrid_sha": groups.sha256[:12]},
    )
    quant_rows = [
        run_quant_seed(
            seed, skip_train=args.skip_train, n_latency=args.n_latency_runs, report_dir=report_dir
        )
        for seed in seeds
    ]
    baselines = {}
    if not args.skip_baselines:
        baselines = run_baselines(
            seeds[0], skip_train=args.skip_train, n_latency=args.n_latency_runs, report_dir=report_dir
        )
    figures = run_failure_analysis(report_dir)
    payload = {
        "seeds": list(seeds),
        "hybrid_protocol": {
            "id": groups.protocol_id,
            "sha256": groups.sha256,
            "path": str(groups.path),
        },
        "quant_seeds": quant_rows,
        "baselines": baselines,
        "figures": figures,
    }
    raw_path = report_dir / "phase2_raw.json"
    raw_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path = report_dir / "phase2_ablation.md"
    write_phase2_markdown(payload, markdown_path)
    print(json.dumps({"wrote": str(markdown_path), "hybrid_f1": quant_rows[0]["variants"]["hybrid"]["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
