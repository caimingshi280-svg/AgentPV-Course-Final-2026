"""Compare CNN and TinyTransformer with the same input-only fake quantization."""

import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.analyze_reply4_prediction_channel import run_a4
from utils.paths import ARTIFACTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model_dir = ARTIFACTS_DIR / "hard" / "baselines"
    rows = []
    for seed in range(42, 47):
        checkpoint = model_dir / f"tinytransformer_seed{seed}" / "tinytransformer_bess_best.pt"
        for architecture, path in (("CNN", None), ("TinyTransformer", checkpoint)):
            result = run_a4(seed, checkpoint_path=path)
            result["architecture"] = architecture
            rows.append(result)
            print(f"Completed {architecture} seed {seed}", flush=True)

    lines = [
        "# Matched input-only fake quantization",
        "",
        "Five reference checkpoints per architecture. Both use the same Hard BESS training",
        "and test splits, shared MinMax versus grouped input scaling, and FP32 weights",
        "and activations. Scaling uses the training split with each checkpoint's feature statistics.",
        "These accuracy measurements describe the input intervention.",
        "",
        "| Model | Seed | FP32 accuracy | Shared input | Grouped input | Change (pp) | Normal/Thermal change (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("CNN", "TinyTransformer"):
        selected = [row for row in rows if row["architecture"] == name]
        for row in selected:
            normal_thermal = row["normal_thermal_subset"]
            change = 100 * (row["acc_hybrid_input"] - row["acc_static_input"])
            nt_change = 100 * (normal_thermal["acc_hybrid_input"] - normal_thermal["acc_static_input"])
            lines.append(
                f"| {name} | {row['seed']} | {row['acc_fp32_no_input_quant']:.4f} | "
                f"{row['acc_static_input']:.4f} | {row['acc_hybrid_input']:.4f} | "
                f"{change:+.2f} | {nt_change:+.2f} |"
            )
        fp32, static, hybrid = (
            mean(row[key] for row in selected)
            for key in ("acc_fp32_no_input_quant", "acc_static_input", "acc_hybrid_input")
        )
        nt_change = 100 * mean(
            row["normal_thermal_subset"]["acc_hybrid_input"]
            - row["normal_thermal_subset"]["acc_static_input"]
            for row in selected
        )
        lines.append(
            f"| {name} | mean | {fp32:.4f} | {static:.4f} | {hybrid:.4f} | "
            f"{100 * (hybrid - static):+.2f} | {nt_change:+.2f} |"
        )
    lines.extend([
        "",
        "The checkpoints retain architecture-specific training and feature statistics.",
        "The frozen ORT QDQ and full PyTorch PTQ studies quantify different interventions.",
    ])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "matched_input_architectures.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "matched_input_architectures.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
