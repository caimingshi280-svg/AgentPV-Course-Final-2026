"""Replay the frozen five-seed CNN table or score a regenerated checkout."""
import argparse
import json
import math
from pathlib import Path

from evaluation.phase2 import main as evaluate
from utils.paths import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reproduced/phase2"))
    parser.add_argument(
        "--allow-training",
        action="store_true",
        help="Train missing checkpoints and report deviations from the frozen table.",
    )
    args = parser.parse_args()
    reference_path = PROJECT_ROOT / "reports" / "research" / "phase2_raw.json"
    if args.output_dir.resolve() == reference_path.parent:
        parser.error("choose an output directory outside reports/research")

    flags = ["--skip-baselines", "--output-dir", str(args.output_dir), "--n-latency-runs", "10"]
    if not args.allow_training:
        flags.append("--skip-train")
    evaluate(flags)
    result_path = args.output_dir / "phase2_raw.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if reference["seeds"] != result["seeds"] or (
        reference["hybrid_protocol"]["sha256"] != result["hybrid_protocol"]["sha256"]
    ):
        raise SystemExit("Seeds or grouped protocol hash differ from the frozen reference.")
    comparisons = []
    for expected, actual in zip(reference["quant_seeds"], result["quant_seeds"], strict=True):
        for variant, metrics in expected["variants"].items():
            ref = metrics["macro_f1"]
            observed = actual["variants"][variant]["macro_f1"]
            comparisons.append({
                "seed": expected["seed"],
                "variant": variant,
                "reference": ref,
                "observed": observed,
                "delta": observed - ref,
            })
    passed = all(math.isclose(row["delta"], 0, abs_tol=1e-4) for row in comparisons)
    summary = {"tolerance": 1e-4, "matches_reference": passed, "comparisons": comparisons}
    output = args.output_dir / "comparison.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if passed else 'DIFF'}: {output}")
    if not passed and not args.allow_training:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
