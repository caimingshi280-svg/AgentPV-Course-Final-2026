# Phase 2 / A2–A3 — grouped hybrid INT8 on Hard BESS

**完成日**：2026-10-28（原截止 10-28；seed 42 曾于 10-26 中断，本日续跑）  
**Hard 协议**：`agentpv-hard-v1`（冻结，见 Phase 1）  
**分组协议**：`configs/hybrid_groups.yaml` · `agentpv-hybrid-v1`  
**SHA-256**：`3527b1c81dcda4ab357a06020b08cbf3884c2a915b6219d10b4fd65c552c2408`  
**种子**：42, 43, 44, 45, 46  
**原始数字**：`reports/research/phase2_raw.json`

> 分组 YAML 在看任何量化数字之前锁定。A2 达不到就如实报升幅，**不改主张、不改 Hard、不改分组**。

---

## 1. 主表（给老师）

Hard BESS test，CNN-1D。mean±std 跨 5 个种子；延迟 / 体积取 seed 42。

| Variant | Macro-F1 mean±std | p95 ms (seed 42) | Size MiB (seed 42) |
|---------|-------------------:|-----------------:|-------------------:|
| CNN-1D FP32 | **0.8359 ± 0.0349** | 0.81 | 0.184 |
| static per-tensor INT8 (MinMax) | **0.8306 ± 0.0327** | 0.10 | 0.058 |
| Entropy/KL INT8 | **0.8306 ± 0.0327** | 0.09 | 0.058 |
| pure per-channel INT8 | **0.8325 ± 0.0379** | 0.10 | 0.062 |
| **grouped hybrid INT8（本文）** | **0.8309 ± 0.0313** | 1.82† | 0.043† |

† hybrid 的延迟与体积是 **PyTorch fake-quant 原型**（输入分组 + 权重量化），不是 ORT QDQ 图。ORT 三列才是可部署 INT8。论文里必须把这两套测法分开写。

**A2 判定**

| 门槛 | 数字 | 结果 |
|------|------|------|
| hybrid ≥ 0.90 | 0.831，且 FP32 天花板只有 0.836 | ❌ |
| hybrid **明显高于** static | Δ = **+0.0003**（噪声级） | ❌ |

合同原文：达不到就报真实升幅与边界，不改主张。Hard 上 **static INT8 几乎不再崩塌**（相对 FP32 只掉 ~0.5 pp），所以「恢复」没有空间。课程 Easy 上的 BESS INT8 0.7058 **不能**直接当 Hard 的 static 对照。

### 逐种子 Macro-F1

| seed | FP32 | static | Entropy | per-channel | hybrid |
|-----:|-----:|-------:|--------:|------------:|-------:|
| 42 | 0.7993 | 0.7950 | 0.7950 | 0.7954 | 0.7995 |
| 43 | 0.8319 | 0.8241 | 0.8241 | 0.8219 | 0.8325 |
| 44 | 0.8219 | 0.8183 | 0.8183 | 0.8166 | 0.8098 |
| 45 | 0.8329 | 0.8321 | 0.8321 | 0.8325 | 0.8319 |
| 46 | 0.8934 | 0.8836 | 0.8836 | 0.8958 | 0.8807 |
| mean | 0.8359 | 0.8306 | 0.8306 | 0.8325 | 0.8309 |

Entropy 与 static 五种子完全同分——在这份 Hard CNN 上，KL 校准没有改到 MinMax 的 clip。per-channel 在 seed 46 略好于 FP32（0.896 vs 0.893），平均仍与 static 同量级。

---

## 2. 给老师的 3–5 行

```
Phase 2 (2026-10-28; original due 10-28):
- Done: locked agentpv-hybrid-v1; Hard BESS CNN INT8 ablation (static / entropy / per-channel / grouped hybrid), 5 seeds; channel-failure plots.
- Key number: hybrid Macro-F1 0.831 ± 0.031 vs static 0.831 ± 0.033 (FP32 ceiling 0.836). A2 ≥0.90: no. Above static: no (Δ +0.0003). On Hard, static INT8 barely drops (~0.5 pp); Easy INT8 0.706 is not the Hard baseline.
- Blocked: none. Failure plots written.
Next: Phase 3 Pi measurements or drop Hardware-Aware from the title (due 11-04).
```

---

## 3. 失败分析（C1 灵魂：bin 被谁偷走）

图在 `reports/research/figures/`。

![range](figures/bess_channel_range.png)

标准化之后 **R_est 的峰峰值极大**（离群点），而 SOC / SoH / sigma_V 的 z-score 动态范围很小。

![bins](figures/bess_int8_bins.png)

若 8 个通道共用一个 MinMax 尺度：SOC、SoH、sigma_V、N_cycle 往往只占 **1–3 个 INT8 码**；R_est 约占 40 档——它是 **尺度的制定者**，不是被压扁的那一个。分组 hybrid 给每个敏感通道独立尺度后，占用码接近满档（~128）。

**机制成立，分类分数不动**：输入 bin 分配被修好了，但 Hard 的 Macro-F1 瓶颈是 Phase 1 已看到的 **Normal ↔ Thermal** 重叠，不是 INT8 精度。所以 A2 的「恢复 0.90」在这份锁定数据上不可达。

![class_mean](figures/bess_class_mean_trajectories.png)

---

## 4. 诊断基线（Hard BESS，seed 42）

| Model | Macro-F1 | p95 ms | Size MiB |
|-------|---------:|-------:|---------:|
| CNN-1D FP32 | 0.799 | 0.81 | 0.184 |
| LSTM-1L hidden=64 | 0.739 | 1.30 | 0.093 |
| Tiny Transformer d=32 | **0.946** | 0.92 | 0.048 |
| Random Forest（展平 60×8） | 0.874 | 50.6 | 48.9 |
| HistGBDT（sklearn；仓库未 pin XGBoost） | **0.947** | 16.1 | 3.72 |

树模型和 Tiny Transformer 在 Hard 上明显强于 CNN-1D。这不是 C1 的主张（C1 卖的是量化机理），但论文必须当诊断基线写出来：Hard 对 CNN 难，对 boosting / 小 Transformer 没那么难。INT8 消融仍只做 CNN，因为那是边缘部署对象。

---

## 5. 方法与实现（对照学习）

1. **先锁分组** `configs/hybrid_groups.yaml`：BESS 敏感 = `R_est, SOC, sigma_V, SoH`；宽动态共用尺度 = `V_term, I, T, N_cycle`；慢直流通道窗级去均值后再量化。
2. **A3 三列对照**走现有 ORT 静态量化（`int8_static.py` 增加 `--calib entropy` / `--per-channel`）。ORT 在含中文的路径上会写丢 `*-inferred.onnx`，量化改在 ASCII 临时目录进行再拷回。
3. **hybrid** 是自定义 PTQ：z-score → 窗级偏移 → 分组 INT8 假量化 → CNN 权重/隐层激活 per-tensor INT8。与 ORT 列隔离，避免「工具不同却放同一张表假装公平」。
4. 复现：`python -m evaluation.phase2`

---

## 6. 对主张的后果（不改句子，改 Limitations）

- C1 的 **Easy INT8 崩塌（0.706）在 Hard 上没有复现**。Hard FP32 已经 ~0.80–0.89，static INT8 只再掉约 0.5 pp。
- 输入通道的 bin 饥饿是真的（失败分析图），但它不是 Hard Macro-F1 的主因。
- A2 失败按合同写入 Limitations；不回拧 Hard σ，不改分组 YAML 去凑 0.90。
- 若后续要把「恢复」做成故事，只能换任务（例如在 **Easy** 上做同一套消融作为附录对照），而不是改已经锁定的 Hard。
