# Reply-4 收尾验收

2026 年 12 月 7 日。

| 检查 | 结果 |
|---|---|
| Hard 数据重建 | 四个数据与标签数组、三份划分 CSV、协议哈希和多故障数均与冻结版本一致。见 [dataset_regeneration.json](dataset_regeneration.json)。 |
| 冻结模型五种子复评 | 25 个 Macro-F1 单元均通过 0.0001 容差。用空白 Python 3.11 虚拟环境按锁定依赖安装后，`pip check` 和同一复评再次通过。见 [工作环境结果](comparison.json) 与 [干净环境结果](clean_runtime_comparison.json)。 |
| 无旧模型从零训练 | 在独立工作目录用重新生成的数据训练五个 CNN。冻结 static/hybrid 的平均为 0.8306/0.8309，新训练为 0.8109/0.8114。新训练保持了相近的相对结果，绝对结果由各自检查点决定。见 [retraining_comparison.json](retraining_comparison.json)。 |
| ORT CPU 成本 | FP32、static、entropy、per-channel 在同一 provider 和线程设置下重测。原 PyTorch FP32 成本从这张表移出。见 [ORT 原始结果](../reply4_negative_result/ort_cpu_cost.json)。 |
| 五种子输入与通道分析 | 五个 CNN 检查点中，敏感组置换影响低于标准组。输入专用 fake-quant 的表现随种子而变。见 [分析及数据](../reply4_negative_result/five_seed_input_probe.md)。 |
| 项目测试 | Python 3.11.9，304 项通过。保留了 18 条 ONNX 导出相关的 TracerWarning。 |
| 本地故障到看板 | 实际 FastAPI 服务与 ONNX 模型经 ASGI 测试客户端验证，云端模拟 LLM、TF-IDF 检索。得到 5 次注入、5 个告警、3 条建议、5 行看板数据。Streamlit 页面另经 AppTest 渲染，无异常。见 [演示记录](../../integration/release_demo.json) 和 [页面检查](../../integration/release_streamlit.json)。 |
| Docker 注册表重建与演示 | 从 Docker Hub 拉取 Python 基础镜像后，无缓存构建默认配置的四个项目镜像。三个常驻服务健康，容器内 Streamlit 无异常。5 次故障场景产生 5 个告警和 3 条建议，三节点编排产生 7 个告警、0 个错误。见 [构建与验收记录](../../integration/release_registry_compose.json) 和 [演示结果](../../integration/docker_registry_demo.md)。 |
| 独立 BESS 现场数据 | 读取并核对了真实 BESS-A 的堆级与簇级各 17,304 行遥测和报警字段。仍缺能对应项目五类的确认标签。本次完成数据可用性核查。见 [现场数据核查](field_bess_review.md)。 |
| 论文交付件 | 当前 Word、11 页单栏 PDF 和 8 页 IEEE 双栏 PDF 同步包含修订数值。核对 LaTeX 的引用键、交叉引用和图片资源，已渲染检查两份 PDF。 |

## 验收范围

- Docker 验收覆盖默认 TF-IDF 与模拟 LLM 的课程演示。可选 dense RAG 和 Chroma 服务未在此次重新验收。
- 真实独立机架的五类确认标签仍缺。论文保留仿真结论及 NASA 电芯老化迁移，并说明外部效度。
- 原 GitHub 地址的未登录核验返回 HTTP 403。此次交付固定的私下审阅包。公开发布前需确认仓库访问权限和各资产的授权范围。
- 给 Omar 的中英文邮件为草稿。审阅与归档材料均为本地文件。
