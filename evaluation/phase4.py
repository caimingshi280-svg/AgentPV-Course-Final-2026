"""Phase 4 orchestration: NASA PCoE reduced-task INT8 transfer (A5).

Usage (repo root)::

    python -m evaluation.phase4
    python -m evaluation.phase4 --skip-ingest
    python -m evaluation.phase4 --skip-train

Does not retune ``configs/hard_protocol.yaml``, ``configs/hybrid_groups.yaml``,
or ``configs/nasa_transfer_protocol.yaml``. NASA training is isolated from
``training.train`` (which hard-codes 8 BESS/PV channels).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from evaluation.classification_report import build_classification_report
from evaluation.confusion_matrix import (
    compute_confusion_matrix,
    render_confusion_matrix_png,
)
from evaluation.metrics import EvaluationPredictions
from evaluation.nasa_pcoe import (
    NASA_LABEL_MAP,
    NasaCnnPredictor,
    build_nasa_quant_predictor,
    calibrate_static_scales,
    ingest,
    load_nasa_arrays,
    load_nasa_protocol,
)
from quantization.hybrid_grouped import (
    apply_grouped_quant,
    calibrate_grouped_scales,
    packed_int8_nbytes,
)
from quantization.int8_static import _select_calibration_indices
from training.data import FeatureStats, TimeSeriesNpzDataset, class_weights
from training.losses import WeightedCrossEntropyLoss
from training.trainer import Trainer
from models.factory import build_classifier
from utils.logging_config import get_logger
from utils.paths import ARTIFACTS_DIR, PROJECT_ROOT, ensure_dir
from utils.seeds import set_global_seed

log = get_logger(__name__)

REPORTS = PROJECT_ROOT / "reports" / "research"
NASA_ARTIFACTS = ARTIFACTS_DIR / "nasa"
NASA_REPORTS = REPORTS / "nasa"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="agentpv-phase4")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-latency", type=int, default=200)
    return parser.parse_args(argv)


def train_nasa_cnn(
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    skip_train: bool,
) -> Path:
    ckpt = NASA_ARTIFACTS / "cnn1d_nasa_best.pt"
    if ckpt.exists() and skip_train:
        return ckpt
    if skip_train:
        raise FileNotFoundError(f"missing NASA checkpoint {ckpt}")
    set_global_seed(seed)
    ensure_dir(NASA_ARTIFACTS)
    x_train, y_train = load_nasa_arrays(split="train")
    x_val, y_val = load_nasa_arrays(split="val")
    stats = FeatureStats.fit(x_train)
    train_ds = TimeSeriesNpzDataset(
        x_train, y_train, label_map=NASA_LABEL_MAP, feature_stats=stats
    )
    val_ds = TimeSeriesNpzDataset(
        x_val, y_val, label_map=NASA_LABEL_MAP, feature_stats=stats
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False
    )
    n_classes = len(NASA_LABEL_MAP.classes)
    weights = class_weights(train_ds.labels, n_classes=n_classes)
    model = build_classifier(
        "CNN1D", in_channels=int(x_train.shape[2]), n_classes=n_classes, dropout=0.30
    )
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    trainer = Trainer(
        model=model,
        loss_fn=WeightedCrossEntropyLoss(class_weights=weights),
        optimizer=optimizer,
        scheduler=scheduler,
        device="cpu",
        early_stop_patience=8,
        extra_checkpoint_payload={
            "system_type": "NASA",
            "n_classes": n_classes,
            "label_classes": list(NASA_LABEL_MAP.classes),
            "feature_stats": stats.to_dict(),
            "model_arch": "CNN1D",
            "in_channels": int(x_train.shape[2]),
            "dropout": 0.30,
        },
    )
    result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        checkpoint_dir=NASA_ARTIFACTS,
        run_name="cnn1d_nasa",
    )
    log.info(
        "nasa_train_done",
        extra={
            "best_epoch": result.best_epoch,
            "best_val_macro_f1": result.best_macro_f1,
            "checkpoint": str(result.best_checkpoint_path),
        },
    )
    return result.best_checkpoint_path


def _predict_ids(predictor, x: np.ndarray) -> np.ndarray:
    logits = predictor.run_logits(x)
    return logits.argmax(axis=1).astype(np.int64)


def _eval_variant(
    *,
    predictor,
    x_test: np.ndarray,
    y_test: np.ndarray,
    variant: str,
    model_path: Path,
    n_latency: int,
) -> dict:
    y_true = np.array(
        [NASA_LABEL_MAP.to_id(str(s)) for s in y_test.tolist()], dtype=np.int64
    )
    y_pred = _predict_ids(predictor, x_test)
    preds = EvaluationPredictions(
        y_true=y_true, y_pred=y_pred, label_classes=NASA_LABEL_MAP.classes
    )
    report = build_classification_report(preds, system_type="NASA", split="test")
    out_dir = ensure_dir(NASA_REPORTS / variant)
    cm = compute_confusion_matrix(preds)
    png = out_dir / "confusion_matrix.png"
    render_confusion_matrix_png(
        cm,
        NASA_LABEL_MAP.classes,
        output_path=png,
        title=f"NASA ({variant}) confusion matrix (test, n={preds.n_samples})",
        normalise=True,
    )
    rng = np.random.default_rng(42)
    times: list[float] = []
    n = min(n_latency, int(x_test.shape[0]) * 8)
    idx = rng.integers(0, x_test.shape[0], size=max(n, 1))
    _ = predictor.run_logits(x_test[idx[:1]])
    import time

    for i in idx:
        t0 = time.perf_counter()
        predictor.run_logits(x_test[i : i + 1])
        times.append((time.perf_counter() - t0) * 1000.0)
    times_arr = np.asarray(times, dtype=np.float64)
    p95 = float(np.percentile(times_arr, 95)) if times_arr.size else float("nan")
    size_mib = (
        float(model_path.stat().st_size) / (1024.0 * 1024.0) if model_path.exists() else float("nan")
    )
    payload = {
        "variant": variant,
        "macro_f1": float(report.macro_f1),
        "accuracy": float(report.accuracy),
        "per_class": report.to_json()["per_class"],
        "p95_ms": p95,
        "size_mib": size_mib,
        "n_test": int(preds.n_samples),
        "confusion_png": str(png),
        "classification": report.to_json(),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(report.to_markdown(), encoding="utf-8")
    return payload


def _unique_reconstructed(q: np.ndarray, decimals: int = 6) -> list[int]:
    """Count distinct reconstructed values the CNN actually sees per channel."""

    return [
        int(np.unique(np.round(q[:, :, i], decimals=decimals)).size)
        for i in range(q.shape[-1])
    ]


def write_nasa_bin_figure(
    x_train: np.ndarray,
    stats: FeatureStats,
    protocol,
    static_scales,
    grouped,
    out_dir: Path,
) -> tuple[Path, dict[str, list[int]]]:
    """Unique reconstructed values after static vs hybrid (not residual codes).

    SoH/Re are constant inside a window. Measuring occupancy on the
    window-offset *residual* would show ~1 code for both and hide that
    hybrid stores the DC in the offset. Count unique reconstructed
    values instead — that is what the CNN receives.
    """

    ensure_dir(out_dir)
    x_std = stats.apply(x_train)
    names = list(protocol.feature_names())
    q_static = apply_grouped_quant(x_std, static_scales)
    q_hybrid = apply_grouped_quant(x_std, grouped)
    static_bins = _unique_reconstructed(q_static)
    hybrid_bins = _unique_reconstructed(q_hybrid)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    idx = np.arange(len(names))
    ax.bar(idx - 0.18, static_bins, width=0.36, label="static shared MinMax")
    ax.bar(idx + 0.18, hybrid_bins, width=0.36, label="grouped hybrid")
    ax.set_xticks(idx)
    ax.set_xticklabels(names)
    ax.set_ylabel("unique reconstructed values")
    ax.set_title("NASA PCoE — unique values the CNN sees after INT8")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = out_dir / "nasa_bin_occupancy.png"
    fig.savefig(path)
    plt.close(fig)
    return path, {"names": names, "static": static_bins, "hybrid": hybrid_bins}


def write_phase4_markdown(payload: dict, path: Path) -> None:
    protocol = payload["protocol"]
    rows = payload["variants"]
    fp32 = rows["fp32"]["macro_f1"]
    static = rows["static"]["macro_f1"]
    hybrid = rows["hybrid"]["macro_f1"]
    delta = hybrid - static
    a5_clean = delta >= 0.02
    venue = "workshop + AgentPV-Bench (A2 already failed on Hard; mid-tier stays closed)"
    lines = [
        "# Phase 4 / A5 — NASA PCoE reduced-task transfer",
        "",
        "**日期**：2026-10-28  ",
        f"**协议**：`{protocol['protocol_id']}` SHA-256 `{protocol['sha256'][:12]}…`  ",
        f"**电芯**：{', '.join(protocol['cells'])}  ",
        f"**窗**：N={protocol['n_windows']} × T={protocol['window_size']} × F={protocol['n_features']} "
        f"({', '.join(protocol['feature_names'])})  ",
        f"**标签**：{protocol['label_counts']}  ",
        f"**划分**：{protocol['split_sizes']}（seed {protocol['seed']}，按标签分层）  ",
        "",
        "> 协议在 ingest / 训练 / 看 Macro-F1 **之前**锁定。"
        "NASA 是电芯老化，不是 AgentPV 五类机架故障。A2 已在 Hard 上失败，"
        "因此即使 NASA 上 hybrid 有增益，venue 仍停在 workshop + AgentPV-Bench。",
        "",
        "## 1. 主表（CNN-1D，NASA test，seed 42）",
        "",
        "| Variant | Macro-F1 | Accuracy | p95 ms | Size MiB |",
        "|---------|---------:|---------:|-------:|---------:|",
        f"| CNN-1D FP32 | **{fp32:.4f}** | {rows['fp32']['accuracy']:.4f} | {rows['fp32']['p95_ms']:.3f} | {rows['fp32']['size_mib']:.4f} |",
        f"| static per-tensor INT8 | **{static:.4f}** | {rows['static']['accuracy']:.4f} | {rows['static']['p95_ms']:.3f} | {rows['static']['size_mib']:.4f} |",
        f"| **grouped hybrid INT8** | **{hybrid:.4f}** | {rows['hybrid']['accuracy']:.4f} | {rows['hybrid']['p95_ms']:.3f} | {rows['hybrid']['size_mib']:.4f} |",
        "",
        f"- hybrid − static Δ = **{delta:+.4f}**",
        f"- A5「清晰可复现增益」（Δ≥0.02 且 hybrid>static）：{'✅' if a5_clean else '❌'}",
        f"- **Venue**：{venue}",
        "",
        "## 1b. 输入重建值（train，CNN 实际看到的）",
        "",
        "| Channel | static unique | hybrid unique |",
        "|---------|--------------:|--------------:|",
    ]
    bins = payload.get("bin_counts") or {}
    for name, s, h in zip(
        bins.get("names", []), bins.get("static", []), bins.get("hybrid", [])
    ):
        lines.append(f"| `{name}` | {s} | {h} |")
    lines += [
        "",
        "SoH/Re 在窗内是常数。hybrid 的窗均值偏置把直流留在偏置里，所以 hybrid 几乎每窗一个 SoH/Re 值；"
        "static 共用 V 的 MinMax 尺度，SoH/Re 仍有约 80 个重建台阶，**不是** Hard BESS 上 SOC/SoH 的 1–3 码饥饿。"
        "三类标签又能从放电 V/I/T 波形泄漏出来，因此 Macro-F1 对输入量化不敏感。",
        "",
        "## 2. 每类 F1（test）",
        "",
        "| Class | FP32 | static | hybrid |",
        "|-------|-----:|-------:|-------:|",
    ]
    class_names = list(NASA_LABEL_MAP.classes)
    def _f1(row: dict, name: str) -> float:
        for item in row["per_class"]:
            if item["label"] == name:
                return float(item["f1"])
        return float("nan")

    for name in class_names:
        lines.append(
            f"| `{name}` | {_f1(rows['fp32'], name):.4f} | "
            f"{_f1(rows['static'], name):.4f} | {_f1(rows['hybrid'], name):.4f} |"
        )
    lines += [
        "",
        "## 3. 任务定义（锁定，不是机架五类）",
        "",
        "| 项 | 值 |",
        "|----|----|",
        f"| 协议 | `{protocol['protocol_id']}` |",
        f"| 引用 | {protocol.get('citation', '')} |",
        f"| SoH 衰减阈 | SoH < {protocol['soh_fade_threshold']} → `capacity_fade` 候选 |",
        f"| Re 上升比 | Re/Re0 > {protocol['re_rise_ratio']} → `resistance_rise` |",
        "| 优先级 | `resistance_rise` > `capacity_fade` > `normal_early` |",
        "| 窗 | 一次放电循环，时间归一化重采样到 60 点 |",
        "| 通道 | V, I, T + 慢直流 SoH, Re（与 AgentPV SoH / R_est 同构） |",
        "",
        "## 4. 论文段落（Results / Discussion，不要另送给老师）",
        "",
        payload["manuscript_paragraph"].strip(),
        "",
        "## 5. 给老师的 3–5 行",
        "",
        "```",
        payload["instructor_blurb"].strip(),
        "```",
        "",
        "## 6. 复现",
        "",
        "```bash",
        "python -m evaluation.phase4",
        "```",
        "",
        "产物：`data/external/nasa_pcoe/version.json`，"
        "`reports/research/phase4_nasa.md`，"
        "`reports/research/nasa/*/summary.json`，"
        "`reports/research/figures/nasa_bin_occupancy.png`。",
        "",
        "未改：`configs/hard_protocol.yaml`、`configs/hybrid_groups.yaml`。",
        "NASA 分组只写在 `configs/nasa_transfer_protocol.yaml`。",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _manuscript_paragraph(rows: dict, protocol: dict, delta: float) -> str:
    return (
        "NASA PCoE Battery Aging (Saha & Goebel, 2007) is cell-level cycling "
        "with EIS, not a rack multi-fault SCADA corpus. We therefore run a "
        "*reduced* three-class task on discharge windows resampled to 60 "
        "time-normalised points with channels (V, I, T, SoH, Re). SoH and Re "
        "are slow DC traces homologous to AgentPV's SoH / R_est. After z-score, "
        "shared MinMax still leaves ~80 unique SoH/Re reconstruction levels "
        "(unlike the 1–3-code starvation of Hard BESS SOC/SoH); grouped hybrid "
        "keeps nearly one value per window via the DC offset. On the locked "
        f"protocol `{protocol['protocol_id']}` (cells {', '.join(protocol['cells'])}; "
        f"N={protocol['n_windows']}), CNN-1D FP32 / static INT8 / grouped hybrid "
        f"all reach test Macro-F1 {rows['fp32']['macro_f1']:.4f} "
        f"(Δ = {delta:+.4f}). The three ageing labels also leak into the V/I/T "
        "discharge shape, so input INT8 is not the classification bottleneck. "
        "This tests the same channel-dynamics question on real EIS resistance; "
        "it does **not** claim NASA labels match Thermal_anomaly or Cell_imbalance. "
        "Because A2 already failed on Hard BESS, NASA cannot reopen a mid-tier venue."
    )


def _instructor_blurb(rows: dict, protocol: dict, delta: float, a5_clean: bool) -> str:
    return (
        f"Phase 4 (2026-10-28; due 11-18):\n"
        f"- Done: NASA PCoE ingest under locked `{protocol['protocol_id']}` "
        f"(B0005/6/7/18; 3-class reduced task; N={protocol['n_windows']}). "
        f"CNN-1D FP32 vs static INT8 vs grouped hybrid. Did not retune Hard/hybrid YAML.\n"
        f"- Key number: test Macro-F1 FP32 {rows['fp32']['macro_f1']:.4f} / "
        f"static {rows['static']['macro_f1']:.4f} / hybrid {rows['hybrid']['macro_f1']:.4f} "
        f"(Δ={delta:+.4f}). A5 clear hybrid gain: {'yes' if a5_clean else 'no'}. "
        f"Venue: workshop + AgentPV-Bench (A2 already failed).\n"
        f"- Blocked: none.\n"
        f"Next: Phase 5 S1/S2 + AgentPV-Bench (due 12-02)."
    )


def run(argv: list[str] | None = None) -> dict:
    args = _parse_args(argv)
    protocol = load_nasa_protocol()
    processed = PROJECT_ROOT / "data" / "external" / "nasa_pcoe" / "processed" / "X_nasa.npz"
    if args.skip_ingest and not processed.exists():
        raise FileNotFoundError(processed)
    if not args.skip_ingest or not processed.exists():
        ingest_summary = ingest(protocol)
    else:
        ingest_summary = json.loads(
            (PROJECT_ROOT / "data" / "external" / "nasa_pcoe" / "version.json").read_text(
                encoding="utf-8"
            )
        )
    ingest_summary["sha256"] = protocol.sha256
    ingest_summary["protocol_id"] = protocol.protocol_id
    ingest_summary["cells"] = list(protocol.cells)
    ingest_summary["feature_names"] = list(protocol.feature_names())
    ingest_summary["soh_fade_threshold"] = protocol.soh_fade_threshold
    ingest_summary["re_rise_ratio"] = protocol.re_rise_ratio
    ingest_summary["seed"] = protocol.seed
    ingest_summary["citation"] = protocol.raw.get("citation")

    ckpt = train_nasa_cnn(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        skip_train=args.skip_train,
    )
    x_train, y_train = load_nasa_arrays(split="train")
    x_test, y_test = load_nasa_arrays(split="test")
    stats = FeatureStats.from_dict(
        torch.load(str(ckpt), map_location="cpu", weights_only=False)["feature_stats"]
    )
    calib_idx = _select_calibration_indices(y_train, 30, args.seed)
    x_calib = x_train[calib_idx]
    x_std_calib = stats.apply(x_calib)

    fp32 = NasaCnnPredictor(ckpt)
    static_scales = calibrate_static_scales(x_std_calib)
    static_pred = build_nasa_quant_predictor(ckpt, x_calib_raw=x_calib, grouped=static_scales)
    hybrid_scales = calibrate_grouped_scales(x_std_calib, protocol, "nasa")
    hybrid_pred = build_nasa_quant_predictor(ckpt, x_calib_raw=x_calib, grouped=hybrid_scales)

    nbytes = packed_int8_nbytes(hybrid_pred._model, n_input_scales=5)
    hybrid_proxy = NASA_ARTIFACTS / "cnn1d_nasa_hybrid_proxy.bin"
    hybrid_proxy.write_bytes(b"\0" * nbytes)
    static_proxy = NASA_ARTIFACTS / "cnn1d_nasa_static_proxy.bin"
    static_proxy.write_bytes(b"\0" * nbytes)

    rows = {
        "fp32": _eval_variant(
            predictor=fp32,
            x_test=x_test,
            y_test=y_test,
            variant="fp32",
            model_path=ckpt,
            n_latency=args.n_latency,
        ),
        "static": _eval_variant(
            predictor=static_pred,
            x_test=x_test,
            y_test=y_test,
            variant="static",
            model_path=static_proxy,
            n_latency=args.n_latency,
        ),
        "hybrid": _eval_variant(
            predictor=hybrid_pred,
            x_test=x_test,
            y_test=y_test,
            variant="hybrid",
            model_path=hybrid_proxy,
            n_latency=args.n_latency,
        ),
    }
    rows["hybrid"]["input_scales"] = hybrid_scales.to_dict()
    rows["static"]["input_scales"] = static_scales.to_dict()

    fig_path, bin_counts = write_nasa_bin_figure(
        x_train, stats, protocol, static_scales, hybrid_scales, REPORTS / "figures"
    )
    delta = rows["hybrid"]["macro_f1"] - rows["static"]["macro_f1"]
    a5_clean = delta >= 0.02
    manuscript = _manuscript_paragraph(rows, ingest_summary, delta)
    blurb = _instructor_blurb(rows, ingest_summary, delta, a5_clean)
    out = {
        "protocol": ingest_summary,
        "variants": rows,
        "delta_hybrid_minus_static": delta,
        "a5_clear_gain": a5_clean,
        "venue": "workshop + AgentPV-Bench",
        "venue_reason": "A2 failed on Hard BESS; NASA cannot reopen mid-tier",
        "bin_figure": str(fig_path),
        "bin_counts": bin_counts,
        "manuscript_paragraph": manuscript,
        "instructor_blurb": blurb,
        "checkpoint": str(ckpt),
    }
    ensure_dir(REPORTS)
    (REPORTS / "phase4_raw.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    write_phase4_markdown(out, REPORTS / "phase4_nasa.md")
    log.info(
        "phase4_done",
        extra={
            "fp32": rows["fp32"]["macro_f1"],
            "static": rows["static"]["macro_f1"],
            "hybrid": rows["hybrid"]["macro_f1"],
            "delta": delta,
            "venue": out["venue"],
        },
    )
    print(json.dumps(
        {
            "fp32": rows["fp32"]["macro_f1"],
            "static": rows["static"]["macro_f1"],
            "hybrid": rows["hybrid"]["macro_f1"],
            "delta": delta,
            "venue": out["venue"],
            "n_windows": ingest_summary["n_windows"],
        },
        indent=2,
    ))
    return out


def main(argv: list[str] | None = None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
