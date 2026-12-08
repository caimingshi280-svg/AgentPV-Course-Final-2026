# AgentPV-Bench review archive manifest

| Item | Included path | Rebuild or verification |
|---|---|---|
| Locked Hard and hybrid YAMLs | `configs/hard_protocol.yaml`, `configs/hybrid_groups.yaml` | Hashes in `data/hard/version.json` and `reports/research/phase2_raw.json` |
| Hard dataset, metadata and fixed split | `data/hard/` | `python -m simulation.generate_dataset` with the locked protocol and paths in the Bench README |
| Reference checkpoints and ONNX graphs | `quantization/artifacts/hard/` | Scoring can regenerate missing artifacts from existing checkpoints, or train missing checkpoints using `--allow-training` |
| Frozen research evidence | `reports/research/` | Replay outputs go to a separate directory |
| Tested dependency snapshot | `requirements/replay-windows-py311.txt` | Python 3.11 with CPU Torch |
| Replay and ORT measurement scripts | `scripts/reproduce_bench.py`, `scripts/benchmark_bench_ort.py` | Bench README |
| NASA ageing transfer | `data/external/nasa_pcoe/`, `configs/nasa_transfer_protocol.yaml` | See the dataset README for original source and attribution |

The full project archive is the review copy. A source checkout may omit generated data and model artifacts. A public mirror is subject to separate verification.

`bench/LICENSE` is the notice included with the Bench directory. The parent project still declares `Academic Use Only` in `pyproject.toml`. Confirm the applicable license for shared code, model artifacts, and data before a public release. NASA data retain their source terms.
