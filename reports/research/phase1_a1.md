# Phase 1 / A1 — Hard-split CNN-1D FP32

**日期**：2026-10-26  
**协议**：`configs/hard_protocol.yaml` · `agentpv-hard-v1`  
**SHA-256**：`00f5a68eec9cab8d4ca6a72fe8c4ca548db909d31ef047596aa20fe7c1c8c802`  
**数据**：`data/hard/version.json`（n=50500，splits 35353 / 7515 / 7632，multi_fault_n=3378）  
**模型**：`quantization/artifacts/hard/cnn1d_{bess,pv}_best.pt`（seed 42，课程默认超参）  
**评测**：test split · `pytorch_fp32` · `reports/research/{bess,pv}/pytorch_fp32/`

> 本表是交给老师的 Phase 1 出口。协议在生成前已锁定，**见结果后不改 YAML**。

---

## 1. 主表（给老师）

Easy 对照取课程已发表数字（`reports/model_eval.md`）：PV / BESS FP32 Macro-F1 **0.9994 / 0.9980**。Hard 数字是本次 test split。

| Split | System | Model | n_test | Macro-F1 | vs Easy | A1 门槛 |
|-------|--------|-------|-------:|---------:|--------:|---------|
| Hard  | **BESS** | CNN-1D FP32 | 3434 | **0.7993** | **−19.87 pp** | ✅ 下降 ≥10 pp **且** 绝对 ≤0.90 |
| Hard  | PV     | CNN-1D FP32 | 4198 | **0.9525** | −4.69 pp | ❌ 未达 10 pp，绝对仍 >0.90 |
| Easy（附录） | BESS | CNN-1D FP32 | 课程 | 0.9980 | — | 不是主张 |
| Easy（附录） | PV   | CNN-1D FP32 | 课程 | 0.9994 | — | 不是主张 |

**A1 判定（合同系统 = BESS）**：通过。C1 卖的是 BESS 窄动态通道，Hard 上 BESS FP32 从 0.998 掉到 0.799，已经「明显更难」。PV 仍然偏易，写入 Limitations，**不回拧协议**。

---

## 2. 可粘贴给老师的 3–5 行

```
Phase 1 (2026-10-26; original due 10-07, started after claim freeze):
- Done: locked agentpv-hard-v1 (noise / confusable pairs / 15% multi-fault), generated 50,500 windows, trained CNN-1D FP32 seed=42.
- Key number (test Macro-F1): Hard BESS 0.799 vs Easy 0.998 (Δ −19.9 pp); Hard PV 0.953 vs Easy 0.999 (Δ −4.7 pp). A1 met on BESS (the C1 system). Protocol will not be retuned.
- Blocked: none.
Next: Phase 2 grouped hybrid INT8 + ablations on this frozen Hard split.
```

---

## 3. 训练过程（seed 42，CPU，课程默认 30 epoch / patience 8）

| System | n_train | n_val | best epoch | best **val** Macro-F1 | epochs run | 约耗时 |
|--------|--------:|------:|-----------:|----------------------:|-----------:|--------|
| BESS | 15698 | 3368 | 30 | 0.8062 | 30（未早停，最后一轮仍在升） | ~80 s |
| PV   | 19655 | 4147 | 8  | 0.9599 | 16（patience=8 早停） | ~64 s |

Val 与 test 方向一致，没有明显过拟合。BESS 在 epoch 30 仍创新高，说明默认 30 epoch 可能略紧；这是训练超参，不是 Hard 协议。Phase 2 的 5-seed 可以把 `epochs` 提到 50、patience 保持 8，但 **A1 数字以本表 test 为准，不再为凑分重训 seed 42**。

---

## 4. 逐类（Hard test）——读懂「难在哪」

### 4.1 BESS（Macro-F1 0.7993）

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| `BESS_Normal` | 0.608 | 0.653 | **0.629** | 752 |
| `Capacity_fade` | 0.947 | 0.902 | 0.924 | 694 |
| `Internal_resistance_increase` | 0.876 | 0.918 | 0.896 | 646 |
| `Thermal_anomaly` | 0.571 | 0.526 | **0.548** | 684 |
| `Cell_imbalance` | 1.000 | 0.999 | 0.999 | 658 |

混淆矩阵要点（行 = 真值）：

- Normal → Thermal **256 / 752**（34%）；Thermal → Normal **312 / 684**（46%）。这是 BESS Hard 的主错误源。
- Capacity_fade → IR **68 / 694**（10%）；IR → Capacity **33 / 646**（5%）。锁定的易混对有重叠，但远没有 Normal↔Thermal 严重。
- Cell_imbalance 几乎完美：`sigma_V` 即使把 `sigma_factor` 收到 `[1.8, 3.5]`，在 σ=0.45 噪声下仍可分。

**含义**：协议想制造的「Capacity ↔ IR 挤在一起」只部分发生；真正把 Macro-F1 拉到 0.80 的是 **Normal ↔ Thermal + 通道相对噪声**。论文 Hard 描述必须按混淆矩阵写，不能假装主难对是 Capacity↔IR。协议仍然冻结。

### 4.2 PV（Macro-F1 0.9525）

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| `PV_Normal` | 0.998 | 1.000 | 0.999 | 1144 |
| `Partial_shading` | 0.877 | 1.000 | 0.935 | 465 |
| `Soiling` | 0.937 | 0.856 | **0.895** | 501 |
| `Bypass_diode_fault` | 1.000 | 0.867 | 0.928 | 487 |
| `String_disconnection` | 1.000 | 1.000 | 1.000 | 507 |
| `Inverter_fault` | 1.000 | 0.996 | 0.998 | 541 |
| `Degradation` | 0.879 | 0.948 | 0.912 | 553 |

易混对按设计在工作：Soiling → Degradation 72/501；Bypass → Partial_shading 65/487。但 String / Inverter / Normal 仍近乎可完美分开，7 类平均下来 Macro-F1 只掉 4.7 pp。PV 不是 C1 主场，不改协议去「把 PV 也打到 0.90」。

---

## 5. 复现命令（本机已跑通）

```bash
python -m simulation.generate_dataset --protocol configs/hard_protocol.yaml ^
  --out-dir data/hard/processed --splits-dir data/hard/splits ^
  --version-path data/hard/version.json

python -m training.train --system bess --seed 42 ^
  --processed-dir data/hard/processed --splits-dir data/hard/splits ^
  --artifacts-dir quantization/artifacts/hard

python -m training.train --system pv --seed 42 ^
  --processed-dir data/hard/processed --splits-dir data/hard/splits ^
  --artifacts-dir quantization/artifacts/hard

python -m evaluation --systems bess pv --variants pytorch_fp32 --split test ^
  --processed-dir data/hard/processed --splits-dir data/hard/splits ^
  --artifacts-dir quantization/artifacts/hard --out-root reports/research
```

核对锁：`data/hard/version.json` 里的 `hard_protocol.sha256` 必须等于对 `configs/hard_protocol.yaml` 原文做 SHA-256。任何改 YAML 数字都会让哈希对不上。

---

## 6. 下一步（Phase 2，不回头改本表）

在**同一份** Hard 数据上做 BESS 量化消融：static per-tensor INT8 / Entropy / per-channel / grouped hybrid。FP32 0.799 是 INT8 的天花板参照：混合量化的恢复目标是相对 **Hard static INT8** 明显提升，合同 A2 写的 ≥0.90 若达不到就如实报升幅，不改主张、不改本协议。
