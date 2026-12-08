# Phase 4 / A5 — NASA PCoE reduced-task transfer

**日期**：2026-10-28  
**协议**：`agentpv-nasa-transfer-v1` SHA-256 `707e95a04af6…`  
**电芯**：B0005, B0006, B0007, B0018  
**窗**：N=579 × T=60 × F=5 (V, I, T, SoH, Re)  
**标签**：{'resistance_rise': 272, 'capacity_fade': 184, 'normal_early': 123}  
**划分**：{'train': 405, 'val': 87, 'test': 87}（seed 42，按标签分层）  

> 协议在 ingest / 训练 / 看 Macro-F1 **之前**锁定。NASA 是电芯老化，不是 AgentPV 五类机架故障。A2 已在 Hard 上失败，因此即使 NASA 上 hybrid 有增益，venue 仍停在 workshop + AgentPV-Bench。

## 1. 主表（CNN-1D，NASA test，seed 42）

| Variant | Macro-F1 | Accuracy | p95 ms | Size MiB |
|---------|---------:|---------:|-------:|---------:|
| CNN-1D FP32 | **0.9596** | 0.9655 | 0.956 | 0.1807 |
| static per-tensor INT8 | **0.9596** | 0.9655 | 1.545 | 0.0423 |
| **grouped hybrid INT8** | **0.9596** | 0.9655 | 2.047 | 0.0423 |

- hybrid − static Δ = **+0.0000**
- A5「清晰可复现增益」（Δ≥0.02 且 hybrid>static）：❌
- **Venue**：workshop + AgentPV-Bench (A2 already failed on Hard; mid-tier stays closed)

## 1b. 输入重建值（train，CNN 实际看到的）

| Channel | static unique | hybrid unique |
|---------|--------------:|--------------:|
| `V` | 155 | 155 |
| `I` | 52 | 52 |
| `T` | 96 | 96 |
| `SoH` | 81 | 405 |
| `Re` | 76 | 348 |

SoH/Re 在窗内是常数。hybrid 的窗均值偏置把直流留在偏置里，所以 hybrid 几乎每窗一个 SoH/Re 值；static 共用 V 的 MinMax 尺度，SoH/Re 仍有约 80 个重建台阶，**不是** Hard BESS 上 SOC/SoH 的 1–3 码饥饿。三类标签又能从放电 V/I/T 波形泄漏出来，因此 Macro-F1 对输入量化不敏感。

## 2. 每类 F1（test）

| Class | FP32 | static | hybrid |
|-------|-----:|-------:|-------:|
| `normal_early` | 0.9474 | 0.9474 | 0.9474 |
| `capacity_fade` | 0.9434 | 0.9434 | 0.9434 |
| `resistance_rise` | 0.9880 | 0.9880 | 0.9880 |

## 3. 任务定义（锁定，不是机架五类）

| 项 | 值 |
|----|----|
| 协议 | `agentpv-nasa-transfer-v1` |
| 引用 | Saha, B. and Goebel, K. (2007). Battery Data Set, NASA Prognostics Data Repository. |
| SoH 衰减阈 | SoH < 0.9 → `capacity_fade` 候选 |
| Re 上升比 | Re/Re0 > 1.2 → `resistance_rise` |
| 优先级 | `resistance_rise` > `capacity_fade` > `normal_early` |
| 窗 | 一次放电循环，时间归一化重采样到 60 点 |
| 通道 | V, I, T + 慢直流 SoH, Re（与 AgentPV SoH / R_est 同构） |

## 4. 论文段落（Results / Discussion，不要另送给老师）

NASA PCoE Battery Aging (Saha & Goebel, 2007) is cell-level cycling with EIS, not a rack multi-fault SCADA corpus. We therefore run a *reduced* three-class task on discharge windows resampled to 60 time-normalised points with channels (V, I, T, SoH, Re). SoH and Re are slow DC traces homologous to AgentPV's SoH / R_est. After z-score, shared MinMax still leaves ~80 unique SoH/Re reconstruction levels (unlike the 1–3-code starvation of Hard BESS SOC/SoH); grouped hybrid keeps nearly one value per window via the DC offset. On the locked protocol `agentpv-nasa-transfer-v1` (cells B0005, B0006, B0007, B0018; N=579), CNN-1D FP32 / static INT8 / grouped hybrid all reach test Macro-F1 0.9596 (Δ = +0.0000). The three ageing labels also leak into the V/I/T discharge shape, so input INT8 is not the classification bottleneck. This tests the same channel-dynamics question on real EIS resistance; it does **not** claim NASA labels match Thermal_anomaly or Cell_imbalance. Because A2 already failed on Hard BESS, NASA cannot reopen a mid-tier venue.

## 5. 给老师的 3–5 行

```
Phase 4 (2026-10-28; due 11-18):
- Done: NASA PCoE ingest under locked `agentpv-nasa-transfer-v1` (B0005/6/7/18; 3-class reduced task; N=579). CNN-1D FP32 vs static INT8 vs grouped hybrid. Did not retune Hard/hybrid YAML.
- Key number: test Macro-F1 FP32 0.9596 / static 0.9596 / hybrid 0.9596 (Δ=+0.0000). A5 clear hybrid gain: no. Venue: workshop + AgentPV-Bench (A2 already failed).
- Blocked: none.
Next: Phase 5 S1/S2 + AgentPV-Bench (due 12-02).
```

## 6. 复现

```bash
python -m evaluation.phase4
```

产物：`data/external/nasa_pcoe/version.json`，`reports/research/phase4_nasa.md`，`reports/research/nasa/*/summary.json`，`reports/research/figures/nasa_bin_occupancy.png`。

未改：`configs/hard_protocol.yaml`、`configs/hybrid_groups.yaml`。
NASA 分组只写在 `configs/nasa_transfer_protocol.yaml`。
