# Matched input-only fake quantization

Five reference checkpoints per architecture. Both use the same Hard BESS training
and test splits, shared MinMax versus grouped input scaling, and FP32 weights
and activations. Scaling uses the training split with each checkpoint's feature statistics.
These accuracy measurements describe the input intervention.

| Model | Seed | FP32 accuracy | Shared input | Grouped input | Change (pp) | Normal/Thermal change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 42 | 0.7941 | 0.3122 | 0.7766 | +46.45 | +4.32 |
| CNN | 43 | 0.8279 | 0.1986 | 0.8177 | +61.91 | +65.95 |
| CNN | 44 | 0.8197 | 0.2027 | 0.8113 | +60.86 | +68.25 |
| CNN | 45 | 0.8299 | 0.2988 | 0.8215 | +52.27 | +19.85 |
| CNN | 46 | 0.8911 | 0.2024 | 0.8838 | +68.14 | +79.74 |
| CNN | mean | 0.8326 | 0.2429 | 0.8222 | +57.93 | +47.62 |
| TinyTransformer | 42 | 0.9464 | 0.1995 | 0.9470 | +74.75 | +95.61 |
| TinyTransformer | 43 | 0.9458 | 0.2015 | 0.9438 | +74.23 | +95.33 |
| TinyTransformer | 44 | 0.9502 | 0.2009 | 0.9467 | +74.58 | +96.24 |
| TinyTransformer | 45 | 0.9554 | 0.1998 | 0.9549 | +75.51 | +97.98 |
| TinyTransformer | 46 | 0.9525 | 0.2015 | 0.9520 | +75.04 | +96.45 |
| TinyTransformer | mean | 0.9501 | 0.2006 | 0.9489 | +74.82 | +96.32 |

The checkpoints retain architecture-specific training and feature statistics.
The frozen ORT QDQ and full PyTorch PTQ studies quantify different interventions.
