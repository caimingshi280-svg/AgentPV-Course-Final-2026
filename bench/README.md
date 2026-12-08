# AgentPV-Bench

AgentPV-Bench supports comparisons of INT8 quantizers and calibration strategies for simulated battery fault diagnosis. It records code occupancy, per-class performance, and Macro-F1 as separate outcomes. The fixed Hard data and grouping protocols provide a common comparison point for researchers working on resource-constrained time-series models.

See [the manifest](MANIFEST.md) for what the review archive contains and [the Hard data card](../data/hard/README.md) for assumptions. The NASA PCoE study is a separate three-class battery-ageing transfer. Field generalization and hardware energy require their own evidence.

## Install and replay

Run from the extracted project root using 64-bit Python 3.11. The requirements snapshot records the Windows validation runtime. PyTorch CPU wheels are served from the PyTorch index.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/replay-windows-py311.txt
.\.venv\Scripts\python.exe -m scripts.reproduce_bench
```

On an existing compatible environment, `python -m scripts.reproduce_bench` is sufficient. It reads the shipped Hard arrays and reference artifacts, scores five CNN variants on the fixed test split for seeds 42–46, and writes a table, per-seed outputs, and `reproduced/phase2/comparison.json`. A replay passes when all 25 Macro-F1 cells match the frozen table within 0.0001. Timing depends on hardware and is not part of this acceptance check; use the dedicated ORT cost entry to reproduce the measurement protocol.

```text
python -m scripts.benchmark_bench_ort --output reproduced/ort_cpu_cost.json
```

## Rebuild from source

Start from an isolated project copy without Hard arrays or model artifacts. Run these from the root. The first command writes the locked data and split; the second trains missing checkpoints, exports ONNX, and scores. Its comparison JSON records deviations from the frozen table for review.

```text
python -m simulation.generate_dataset --protocol configs/hard_protocol.yaml --out-dir data/hard/processed --splits-dir data/hard/splits --version-path data/hard/version.json
python -m scripts.reproduce_bench --allow-training
```

The Hard split is generated once with seed 42. Seeds 42–46 vary the CNN training and calibration on that split. Keep both protocol YAMLs fixed. Document changes in hardware, PyTorch, ONNX Runtime and thread settings when interpreting results.

The release validation regenerated all arrays and split CSVs exactly. With the shipped reference artifacts, all 25 frozen scores passed in both the working environment and an empty Windows Python 3.11 environment installed from the dependency snapshot. With regenerated arrays and new training, the average Macro-F1 was 0.8109 for static and 0.8114 for grouped hybrid (+0.0005). The reference numbers remain tied to the shipped checkpoints. See the [retraining comparison](../reports/research/reproduction/retraining_comparison.json) for the observed score differences.

| CNN reference | Test Macro-F1 (mean ± sample SD) |
|---|---:|
| FP32 | 0.8359 ± 0.0349 |
| Static INT8 | 0.8306 ± 0.0327 |
| Entropy INT8 | 0.8306 ± 0.0327 |
| Per-channel INT8 | 0.8325 ± 0.0379 |
| Grouped hybrid | 0.8309 ± 0.0313 |

The frozen [ablation](../reports/research/phase2_ablation.md) provides the original results, and [Reply-4 evidence](../reports/research/reply4_negative_result/) provides additional analyses. Use the [citation guide](CITATION.md) for references. See the [manifest](MANIFEST.md) for license scope.
