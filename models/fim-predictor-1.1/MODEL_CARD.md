# SkyFree FIM Predictor 1.1 模型卡（Synthetic Preview）

## 1. 家庭与版本

- 模型家族：SkyFree FIM Predictor 1.1
- 版本标签：`1.1.0-synthetic-preview`
- 许可证：MIT（继承仓库根目录 `LICENSE`）
- 当前首选：**Pro-250K**（`motion_250k`，251,453 参数）

> 本目录中的权重是**合成数据 10 轮筛选模型**，用于开源预览、接口验证和后续架构对比。它们不是生产级预测器，不能宣称真实世界准确率；真实人工标注当前仍为 0。

## 2. 模型矩阵

| 档位 | 名称 | variant | 参数量 | ONNX 字节 | PT 文件 | ONNX 文件 | synthetic val joint_acc | synthetic val_loss | synthetic time MAE |
|---|---|---|---:|---:|---|---|---:|---:|---:|
| Nano | FIM Predictor 1.1 Nano 58K | `motion` | 58,405 | 292,509 | `fim-predictor-1.1-nano-58k.pt` | `fim-predictor-1.1-nano-58k.onnx` | 0.175 | 4.540933 | 0.265169 |
| Flash | FIM Predictor 1.1 Flash 100K | `motion_100k` | 101,901 | 466,334 | `fim-predictor-1.1-flash-100k.pt` | `fim-predictor-1.1-flash-100k.onnx` | 0.175 | 4.429164 | 0.264002 |
| **Pro（首选）** | **FIM Predictor 1.1 Pro 250K** | `motion_250k` | **251,453** | 1,064,334 | `fim-predictor-1.1-pro-250k.pt` | `fim-predictor-1.1-pro-250k.onnx` | 0.265 | 3.955067 | 0.262725 |
| Ultra | FIM Predictor 1.1 Ultra 500K | `motion_500k` | 498,517 | 2,052,370 | `fim-predictor-1.1-ultra-500k.pt` | `fim-predictor-1.1-ultra-500k.onnx` | 0.320 | 4.027976 | 0.265903 |

模型可通过 `build_predictor("nano" | "flash" | "pro" | "ultra")` 或对应 variant 名称构建：

```python
from training.predictor.model_v1 import build_predictor, load_checkpoint

model = build_predictor("pro")          # 250K 首选
model, meta = load_checkpoint("models/fim-predictor-1.1/fim-predictor-1.1-pro-250k.pt")
```

## 3. 输入输出契约

- 输入：
  - `history`：`(batch, 8, 64, 64)`，8 帧灰度历史，归一化到 `[-1, 1]`
  - `dt`：`(batch,)` 或 `(batch, 1)`，预测时间间隔，默认 1.0
  - `ui_state`：`(batch, 48)`，结构化 UI 上下文；当前默认全零，不使用未来 AX 信息
- 输出头：
  - `future_state`：8 维结构化未来变化状态
  - `change_type_logits`：9 类变化类型
  - `component_logits`：9 类组件
  - `intent_logits`：8 类意图
  - `time_to_change` / `time_sigma`：变化时间点与时间不确定性
  - `confidence_logit`：联合置信度

## 4. 训练数据与指标声明

- 数据目录：`training/data/predictor_temporal_v2_small`
- 数据来源：全部 `source=synthetic`、`label_source=synthetic`
- 规模：train 800 / val 200，seed 42，batch 64，10 epochs，CPU 2 线程
- Session 隔离：train 134 个 session / val 34 个 session；背景不重叠
- 合成/弱标注/真实人工标注严格分开；本模型卡所有指标均为 **synthetic**，不是真实世界准确率
- Persistence 基线：`joint_acc=0.060`、`time_mae=0.339000`
- 完整报告：`docs/FIM-Predictor-1.1-容量阶梯-100K-250K-500K.md`

## 5. 安全边界

- 仅用于 **Shadow Mode / observe_only**，输出只作为联网大模型规划器的参考摘要。
- `predictor_may_execute=false`，不包含动作执行字段，不能直接控制鼠标键盘。
- 任何真实桌面动作仍必须经过 `PolicyEngine` / Guardian 安全审核。
- 本预览权重尚未完成真实人工标注评测与 OOD/置信度校准，整体审查仍为 NO-GO。

## 6. 校验和

见同目录 `SHA256SUMS.txt`。使用前建议核对：

```bash
cd models/fim-predictor-1.1 && shasum -a 256 -c SHA256SUMS.txt
```