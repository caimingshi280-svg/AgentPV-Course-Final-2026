# Five-seed Normal–Thermal probe

All five CNN checkpoints were evaluated on the same Hard test split. A3 permutes one channel at a time and measures the drop in the FP32 Normal–Thermal logit margin. A4 varies only the input fake-quantizer with CNN weights and activations held at FP32.

| Training seed | A3 sensitive group margin drop | A3 standard group margin drop | A4 grouped minus shared input accuracy on Normal/Thermal (percentage points) |
|---:|---:|---:|---:|
| 42 | 0.0343 | 0.0542 | +4.32 |
| 43 | 0.0752 | 0.2087 | +65.95 |
| 44 | 0.1108 | 0.2677 | +68.25 |
| 45 | 0.0507 | 0.1598 | +19.85 |
| 46 | 0.1730 | 0.5147 | +79.74 |

The sensitive-group permutation effect is lower in every checkpoint. The response to input scaling varies with the checkpoint. Seed 42 has the smallest Normal–Thermal improvement and its near-cancelling flips do not represent the other seeds. The shared input-only scale can be far more destructive than the full ORT QDQ calibration path, where static stays close to FP32. The input probe and the full quantizer comparison measure different interventions and endpoints.

Run `python -m scripts.analyze_reply4_prediction_channel --all-seeds` from the project root. Full per-seed measurements are in [five_seed_input_probe.json](five_seed_input_probe.json).
