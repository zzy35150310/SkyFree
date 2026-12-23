# FIM Predictor 1.0 · 阶段四交付报告：模型设计（A/B 方案对比与实现）

日期：2026-12-24
状态：阶段四架构设计、A/B 对比与模型实现完成；**未开始阶段五训练**（本文件中的延迟/参数量均为随机初始化实测，不含任何准确率）。
约束：不修改 FIM v2 流程；不覆盖已有原型 `training/predictor/model.py`（synthetic smoke 原型保留）；本阶段代码写入新文件。

## 1. 输入 / 输出契约

| 项目 | 定义 |
|---|---|
| 历史输入 | `history: (B, 8, 64, 64)` float32 归一化灰度帧（[-1,1]；单样本可传 `(8,64,64)`） |
| 可选时间间隔 | `dt: (B,)` 秒，缺省全 1.0 |
| 可选 UI 特征 | `ui_state: (B, 48)` float32，缺省全 0；只允许输入当前/过去特征，禁止喂未来 AX 信息防止标签泄漏 |
| 未来 UI 状态 | 方案 B：8 维结构化状态（[0,1]）；方案 A：16×16 未来灰度视觉特征（tanh [-1,1]） |
| 未来事件 | `change_type`(9 类)、`component`(9 类)、`intent`(8 类) logits |
| 时间估计 | `time`（softplus ≥0 秒）+ `time_sigma`（softplus，clamp [0.02,5.0]） |
| 置信度 | `confidence_logit` + `predict()` 中 `confidence∈[0,1]`（未校准，阶段五需测 ECE） |
| 不确定性 | `uncertainty_score∈[0,1]` + `uncertainty_flag`（阈值默认 0.55） |

标签词表复用 `training/synth.py` 的 `CHANGE_TYPES` / `COMPONENTS` / `INTENTS`，与现有 FIM 数据一致。

## 2. A/B 方案对比（任务书要求）

两方案共用完全相同的轻量时序主干：
- 共享逐帧 CNN 编码器：`1→16→32→48`（三次 stride-2：64→32→16→8，AdaptiveAvgPool→48 维/帧，18,768 参数）；
- 上下文编码：`dt→8`、`ui_state(48)→16`（816 参数）；
- `GRU(input=48+24, hidden=64)`（26,496 参数）；
- Fusion `Linear(64+24→80)+LayerNorm+ReLU+Dropout`（7,280 参数）；
- 事件/时间/置信度头：change(9)、component(9)、intent(8)、time(1)、time_log_sigma(1)、confidence(1)（合计 2,349 参数）。

| 方案 | Future State Head | 参数量（实测） | CPU 单线程 median | CPU 单线程 P95 |
|---|---|---:|---:|---:|
| A 直接预测未来视觉特征 | `Linear(80→256)`，输出 16×16 灰度视觉特征（20,736 参数） | **76,429** | 0.9535 ms | 1.7985 ms |
| B 预测结构化 UI 状态与事件 | `Linear(80→8)` 结构化状态（648 参数） | **56,341** | 0.9140 ms | 1.5445 ms |

差值：A 比 B 多 **20,088** 参数（`20736 - 648`）；两者均远小于 FIM v2 的 609,747 参数。

**决定：采用方案 B**（`StructuredFIMPredictor`，`ARCH="fim_predictor_1.0_structured_gru"`，`FIMPredictorV1 = StructuredFIMPredictor`）。
理由：
1. B 的 Future State Head 只输出 8 维确定性图像统计状态，比 256 维像素回归更抗弱标签噪声（真实数据当前只有 `weak_label`，不是人工像素真值）；
2. 参数量更小（56,341）、CPU 延迟更低，适合 2GB 可用内存和 ONNX CPU 部署；
3. 保留 A 作为消融对照（`build_predictor("A")`），阶段五可在 synthetic 上做小规模对比，但不盲目扩大网络。

## 3. 结构化未来状态定义（方案 B）

`STATE_FEATURE_NAMES`（8 维，目标由 `training/predictor/structured_state.py::structured_state_target` 从当前帧/未来帧确定性计算，值域 [0,1]）：

| 维度 | 含义 |
|---|---|
| `changed_ratio` | 绝对灰度差 > 0.06（≈15/255）像素占比 |
| `mean_abs_diff` | 平均绝对灰度差 |
| `bright_ratio` | 明显变亮像素占比 |
| `dark_ratio` | 明显变暗像素占比 |
| `brightness_delta` | mean(future)-mean(current) 线性映射到 [0,1]，0.5 为不变 |
| `contrast_delta` | std(future)-std(current) 线性映射到 [0,1]，0.5 为不变 |
| `layout_shift` | 4×4 粗块（每块 8×8，32×32 目标图）变化块占比 |
| `center_change` | 中心一半区域平均绝对灰度差 |

说明：这是图像统计目标，不是人工标注，也不使用未来标签词表；阶段五接入真实弱标注数据时仍需在 `metrics` 中与真实人工标签分开报告。

## 4. 不确定性与置信度实现

`compute_uncertainty()`（`training/predictor/model_v1.py`）：
- `event_entropy`：change/component/intent 三个 softmax 分布归一化熵的平均，∈[0,1]；
- `confidence = 0.5*sigmoid(confidence_logit) + 0.5*mean(max prob)`，∈[0,1]；
- `time_uncertainty = time_sigma / (time + time_sigma + ε)`，∈[0,1]；
- `uncertainty_score = 0.55*event_entropy + 0.25*(1-confidence) + 0.20*time_uncertainty`；
- `uncertainty_flag = uncertainty_score > threshold`（默认 0.55）。

明确限制：这是启发式分数，**未经校准**；阶段五必须在验证集上检查 ECE 后才可讨论“置信度可靠”，阶段七只能作影子模式参考。

## 5. 代码与测试

| 文件 | 内容 |
|---|---|
| `training/predictor/model_v1.py` | 共用主干、方案 A `VisualFeatureFIMPredictor`、方案 B `StructuredFIMPredictor`（`FIMPredictorV1`）、`build_predictor`、`compute_uncertainty`、`save_checkpoint`/`load_checkpoint`（默认拒绝覆盖） |
| `training/predictor/structured_state.py` | 8 维结构化未来状态目标计算、`target_info()` |
| `training/predictor/compare_phase4.py` | A/B 参数量与 CPU 单线程延迟实测脚本 |
| `training/tests/test_predictor_phase4.py` | 7 项测试：前向形状/范围、可选输入生效与校验、参数预算与差值、不确定性强弱样例、checkpoint 往返与不覆盖、结构化状态语义、对比脚本 |

可复现命令与实测结果：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python -m pytest tests/test_predictor_phase4.py -p no:warnings
# 7 passed in 1.37s

.venv/bin/python predictor/compare_phase4.py \
  --out outputs/predictor/phase4_model_compare.json --iters 100 --warmup 20
# A_parameters=76429, B_parameters=56341, delta=20088
# A median=0.9535ms P95=1.7985ms; B median=0.9140ms P95=1.5445ms
```

产物：`training/outputs/predictor/phase4_model_compare.json`（被 `.gitignore` 忽略，不提交）。
延迟为随机初始化模型、CPU 单线程、batch=1 的 100 次实测；不是 ONNX 延迟（ONNX 导出在阶段五）。

## 6. 风险 / 待确认

1. 结构化状态目标是图像统计量，只能刻画“变化强度/方向/布局”，不能单独表达 button/dialog 等语义；语义仍由事件分类头承担。
2. 置信度与不确定性分数未校准；阶段五需在 synthetic 验证集报告 ECE，真实数据不足时不得宣传真实世界可靠性。
3. 阶段五训练数据现状：真实弱标注数据集仅 1 条样本（阶段三冒烟），不足以训练/评估；阶段五计划先在 synthetic 数据集（`predictor_mix_en` / `predictor_mix_zh`）上小规模跑通训练/验证/ONNX/Persistence Baseline，并在报告中明确标注 “synthetic only”，不冒充真实准确率。
4. 本阶段未修改 FIM v2 原有训练流程；阶段七接入时继续保留 FIM v2 独立运行。