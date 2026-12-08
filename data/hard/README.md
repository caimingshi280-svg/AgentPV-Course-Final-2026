# Hard simulation data card

Protocol lock: `configs/hard_protocol.yaml` (`agentpv-hard-v1`, locked 2026-10-26).

First full generation: **2026-10-26T04:22:14Z**, n=50500, splits 35353/7515/7632,
`multi_fault_n=3378`, YAML SHA-256 `00f5a68eec9cab8d4ca6a72fe8c4ca548db909d31ef047596aa20fe7c1c8c802`.
A1 numbers: [Hard vs Easy](../../reports/research/phase1_a1.md).

## How the data were generated

- The generator produces 28,000 simulated PV windows and 22,500 BESS windows, using seed 42 for one fixed 70/15/15 split and 60 samples at 1 Hz per window. Model-training and calibration seeds 42–46 reuse that split.
- Gaussian noise is applied after injection and is relative to each window's channel standard deviation, with multipliers of 0.35 for PV and 0.45 for BESS.
- Each non-normal window with a defined paired fault has a 0.15 probability of receiving the second injector. The primary fault remains the target label. This produced 3,378 multi-fault windows, 6.69% of all 50,500 windows.
- The protocol tests methods under known simulated noise and class overlap. Field sensor dependencies, fault co-occurrence and label practices may differ. The separate NASA lab dataset studies three ageing classes on cells and supplies no rack-scale fault labels.

```text
python -m simulation.generate_dataset --protocol configs/hard_protocol.yaml --out-dir data/hard/processed --splits-dir data/hard/splits --version-path data/hard/version.json
```

`version.json` records the YAML SHA-256. Do not retune the YAML after this file exists.
