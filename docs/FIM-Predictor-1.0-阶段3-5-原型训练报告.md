# FIM Predictor 1.0 · 数据生成与小规模训练报告

- 日期：2026-12-23
- 数据来源声明：本轮全部训练/验证数据均为 **synthetic**（合成场景 + 真实截图背景合成），**不是真实人工标注**，以下指标只能作为合成基线，不能当作真实世界准确率。
- 对应任务书：阶段二（设计稿）、阶段三（数据生成原型）、阶段四/五（结构对比与训练冒烟）。

## 1. 新增的「适合未来预测」的训练数据

生成脚本：`training/predictor/synth_future.py`

与旧 FIM v2 数据的区别：

- 输入 8 帧历史（`temporal` 8×64×64），目标为 1 秒后的未来帧（`images/*.jpg`，128×128，JPEG 存盘控制体积）；
- 标签是未来帧对应的 `change_type / component / intent`；
- `meta.time_to_change` 对变化样本从 `{0.2, 0.4, 0.6, 0.8, 1.0}` 秒中确定性采样，idle 场景固定 1.0，让时间预测头有可学信号；
- idle 场景（`idle_unknown`、`idle_canvas`）权重加倍，使 `none/idle/unknown` 占比约 20%，更接近“界面经常不变”的真实预测任务；
- 每条记录显式写入 `source="synthetic"`、`label_source="synthetic"`、`label_confidence=1.0`，不会冒充人工标注；
- 45% 样本使用真实桌面截图（`logs/general/screenshots`，138 张）作背景裁片，其余为纯合成背景。

本次实际生成：

| 数据集 | train | val | 中文 | real_ratio | real_count | 体积 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `training/data/predictor_mix_en` | 3600 | 500 | 否 | 0.45 | 1881 | 171MB |
| `training/data/predictor_mix_zh` | 3000 | 500 | 是 | 0.45 | 1556 | 145MB |
| **合计** | **6600** | **1000** | 中英混合 | — | 3437 | **316MB** |

类别分布（合并两套）：`none` 1520、`selection/focus/scroll` 各约 1140、`text_change/disappear/click` 等次之；idle 场景占比约 20%。`labels.jsonl` 每条记录含 `session_id`、`source`、`label_source`、`label_confidence`、`meta.time_to_change`、`meta.dt_seconds` 等字段。

## 2. 模型结构选择（方案 A vs B）

- 方案 A：直接预测未来视觉特征（高维/深度特征），适合自监督但需要更多数据和更大解码器，CPU 部署成本高。
- 方案 B：预测结构化未来状态与事件 + 粗粒度未来视觉状态。本项目选 **B 的轻量版本**：
  - 输入：8×64×64 历史灰度帧 + 标量 `dt=1.0s`（不使用未来 AX，避免标签泄漏）；
  - 轻量 CNN 时序编码器（3 层 Conv + BN + ReLU + GAP）→ 128 维融合层；
  - 四个头：Future State（残差形式：最后一帧 + 有界 delta，输出 1×32×32 灰度未来状态）、Event（change/component/intent 三头）、Time（softplus 秒数）、Confidence（logit）。
- 实现文件：`training/predictor/model.py`，参数量 **220,076**，`arch="fim_predictor_1.0_smoke"`。
- Future State 采用残差设计：以最后一帧历史作为 Persistence 基准，再学习有界增量，避免状态头从零学起。

## 3. 训练配置与结果

命令：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
training/.venv/bin/python training/predictor/train_predictor.py \
  --epochs 10 --batch-size 64 --lr 2e-3 --device cpu \
  --out training/outputs/predictor/fim_predictor_1.0_proto.pt \
  --metrics training/outputs/predictor/metrics.json
```

- 训练集 6600 / 验证集 1000（均来自 `predictor_mix_en`、`predictor_mix_zh` 的 train/val 划分）。
- CPU 训练 10 epochs，耗时 **177.4s**，best epoch 10。
- 结果（验证集 1000 样本）：

| 指标 | FIM Predictor 原型 | Persistence Baseline（预测不变） |
| --- | ---: | ---: |
| Future State MSE（越低越好） | **0.1111** | 0.1501 |
| change_type acc / Macro-F1 | **0.741** / **0.7509** | 0.112 / 0.0224 |
| component acc / Macro-F1 | **0.820** / **0.7623** | 0.056 / 0.0118 |
| intent acc / Macro-F1 | **0.788** / **0.7767** | 0.112 / 0.0252 |
| joint acc（三类同时正确） | **0.659** | 0.056 |
| time_mae（秒） | **0.238** | 0.357 |
| confidence mean / ECE | 0.726 / 0.078 | — |
| CPU 推理 median / P95 | 0.609ms / 1.821ms | — |
| ONNX 文件大小 | 887,119 字节（~0.85MB） | — |
| ONNX Runtime CPU median / P95 | 0.236ms / 0.380ms | — |

- ONNX / PyTorch 输出一致性：5 个输出头 `max_abs_diff` 最大 **3.81e-6**（opset 17，onnxruntime 1.32.0）。
- 测试：`training/.venv/bin/python -m pytest tests -q` **39 passed**（原有 35 + 新增 Predictor 4）。

## 4. 产物位置

- 数据：`training/data/predictor_mix_en`、`training/data/predictor_mix_zh`（`.gitignore` 忽略 `training/data/`，未入库）
- 生成脚本：`training/predictor/synth_future.py`
- 数据集/模型/训练：`training/predictor/{future_dataset.py,model.py,train_predictor.py}`
- checkpoint：`training/outputs/predictor/fim_predictor_1.0_proto.pt`（875KB）
- ONNX：`training/outputs/predictor/fim_predictor_1.0_proto.onnx`（866KB）
- 指标：`training/outputs/predictor/metrics.json`
- 测试：`training/tests/test_predictor.py`

## 5. 明确限制（未完成项）

1. 以上是 **synthetic 验证集**成绩，不是真实世界测试；真实桌面独立 Session 测试（阶段六）尚未进行。
2. 数据集来自现有 FIM 合成模板的「8 帧 before → 1 帧 after」重排，**没有真实录屏连续帧**，也没有人工标注；真实采集/标注工具（阶段三）仍待实现。
3. `time_to_change` 目前是合成标签，不是真实变化发生时刻的测量值。
4. 模型尚未接入 SkyFree 运行时（阶段七 Shadow Mode 未做），也未把预测与真实差异写入日志。
5. 本轮没有改动既有 FIM v2 的任何训练流程或文件；新增文件均保持为未提交状态，未混入原有未提交改动。