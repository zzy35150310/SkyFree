# FIM Predictor 1.1-250K 校准文件（新增，不替代旧 manifest）

本文件是 250K 档的**运行时可选取后处理校准**说明，新文件为：

- `fim-predictor-1.1-250k.calibration.json`
- SHA256：`2a500e359761c4d124624806a3a5f370a40b453c6428342f3f521d74c6378312`

旧有 `fim-predictor-1.1-250k.pt`、`fim-predictor-1.1-250k.onnx`、`manifest.json`、`SHA256SUMS.txt`、`MODEL_CARD.md` 未修改；校准文件独立存放，不改权重。

## 绑定与用途

- 仅针对 `fim-predictor-1.1-250k`（250K 参数 motion 架构）。
- 拟合数据：**synthetic `predictor_temporal_v2_small`**（train 800 拟合 OOD，val 200 奇偶半划分选置信度收缩系数）。真实人工标注为 0；**不是真实世界准确率**。
- 方法：
  - 7 维帧统计 Mahalanobis OOD（阈值 6.5）→ OOD 时 `confidence <= 0.2`、`uncertainty_score >= 0.9`、`uncertainty_flag=true`；
  - 分布内 `confidence *= 0.56`，`uncertainty_score` 按 `0.25*(conf_raw-conf_cal)` 回补，阈值 `0.58`。
- 默认运行时自动加载；缺文件或格式错误时记录错误并退化为未校准，不阻断推理。
- 安全边界：`observe_only`、`predictor_may_execute=false`、`requires_policy_review=true`。

详细报告见 `docs/FIM-Predictor-1.1-250K-校准与OOD门控.md`。