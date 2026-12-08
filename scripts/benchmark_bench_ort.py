"""Measure the seed-42 Hard CNN graphs on one CPU runtime."""
import argparse
import json
import platform
from pathlib import Path

import onnxruntime as ort

from evaluation.latency_benchmark import benchmark_latency
from utils.paths import ARTIFACTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suffixes = {"fp32": "", "static": "_int8_static", "entropy": "_int8_entropy",
                "perchannel": "_int8_perchannel"}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    rows = {}
    for variant, suffix in suffixes.items():
        path = ARTIFACTS_DIR / "hard" / f"cnn1d_bess{suffix}.onnx"
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name
        timing = benchmark_latency(
            lambda window: session.run(None, {input_name: window}),
            window_size=60,
            in_channels=8,
        )
        size = path.stat().st_size
        rows[variant] = {**timing.to_json(), "bytes": size, "mib": size / 2**20}
    payload = {
        "provider": "CPUExecutionProvider",
        "intra_threads": 1,
        "inter_threads": 1,
        "ort": ort.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": 42,
        "models": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
