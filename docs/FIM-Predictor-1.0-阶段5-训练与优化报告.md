# FIM Predictor 1.0 · 阶段五交付报告：训练与优化（synthetic baseline）

日期：2026-12-24
状态：阶段五完成小规模 synthetic 训练、验证、Persistence Baseline 对比、断点续训与 ONNX 导出/一致性/延迟验证；**未开始阶段六真实世界测试**。
数据声明：本轮训练/验证全部来自 `training/data/predictor_mix_en`，`labels.jsonl` 中每条均为 `source=synthetic, label_source=synthetic`（3600 train / 500 val）。**所有指标都是合成数据成绩，不是真实世界准确率，也不是人工标注成绩。** 真实弱标注数据集目前仅 1 条样本（阶段三冒烟），不足以训练或评估，未混入本轮结论。

## 1. 本阶段实现

| 任务书要求 | 实现 |
|---|---|
| PyTorch / CPU 训练 | `training/predictor/train_v1.py`，CPU 2 线程，`AdamW(lr=1e-3, wd=1e-4)` + CosineAnnealingLR |
| 支持断点续训 | 每轮保存 `fim_predictor_v1_last.pt`（模型/优化器/调度器/epoch/best/wait）；`--resume <last.pt>` 从下一轮继续并追加日志（测试验证 2 轮→3 轮） |
| 训练日志 | `train_log.jsonl` 每轮记录 lr、train_loss、val_loss、val 指标、is_best、耗时 |
| 验证集评估 | `evaluate()` 在 500 条 synthetic val 上计算状态/事件/时间/ECE/不确定性指标 |
| Early Stopping | `patience=3, min_delta=1e-4`（本轮 8 轮持续改善，未触发早停） |
| 模型参数量统计 | `count_parameters()` = **56,341**（`fim_predictor_1.0_structured_gru`） |
| ONNX 导出 | `training/predictor/onnx_v1.py` 导出 `fim_predictor_v1.onnx`（opset 17，动态 batch，**238,391 字节**） |
| 保存最佳 checkpoint | 按 val_loss 保存 `fim_predictor_v1_best.pt`（243,675 字节），加载后复评 |
| 固定随机种子/依赖 | `seed=42`，记录 Python 3.14.7 / torch 2.15.0 / numpy 2.5.5 / pillow 13.0.0 / onnx 1.23.2 / onnxruntime 1.32.0 |
| Persistence Baseline | 预测下一秒不变：`change_type=none(0), component=unknown(8), intent=idle(0), time=1.0, structured_state=[0,0,0,0,0.5,0.5,0,0]`，同一 val loader 评估 |
| 数据集适配 | `training/predictor/dataset_v1.py` 支持 synthetic（temporal/frame/ax）和阶段三 real weak（history/frame/future/labels 字典）；保留并统计 `source/label_source` |
| 训练帧 JPEG | synthetic 未来图与真实帧均为 JPEG；历史为 8×64×64 `.npy` uint8（沿用已有数据，未新增视频） |

损失组成（`_loss_terms`）：`CE(change)+CE(component)+CE(intent) + 2.0*MSE(state) + 1.0*SmoothL1(time) + 0.2*GaussianNLL(time,sigma) + 0.5*BCE(confidence_logit, joint_correct)`。

## 2. 可复现命令与实测结果

### 2.1 先小规模冒烟（64 train / 32 val，1 轮）

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py \
  --run-dir outputs/predictor/v1_phase5_smoke_test \
  --train-dirs data/predictor_mix_en --val-dirs data/predictor_mix_en \
  --epochs 1 --batch-size 16 --max-train-samples 64 --max-val-samples 32 \
  --threads 2 --onnx-iters 5 --latency-iters 5
```

结果：训练/验证/ONNX 导出/一致性检查全部跑通，ONNX 238,391 字节，ONNX vs PyTorch max_abs_diff=2.4e-07（随机初始化 1 轮模型，仅验证流程，不作为成绩）。输出目录 `training/outputs/predictor/v1_phase5_smoke_test/`（ignored）。

### 2.2 正式 synthetic 小规模训练（3600 train / 500 val，8 轮）

```bash
.venv/bin/python predictor/train_v1.py \
  --run-dir outputs/predictor/v1_phase5_en \
  --train-dirs data/predictor_mix_en --val-dirs data/predictor_mix_en \
  --epochs 8 --batch-size 64 --seed 42 --patience 3 --threads 2 \
  --onnx-iters 100 --latency-iters 100
```

- 训练：8 轮，best epoch=7，best val_loss=0.139665，early_stopped=false，8 轮合计约 117.92s（约 15s/轮）。
- 数据：`train_sources={"source=synthetic|label_source=synthetic": 3600}`，`val_sources={"source=synthetic|label_source=synthetic": 500}`。
- 产物（均被 `.gitignore` 忽略）：
  - `training/outputs/predictor/v1_phase5_en/fim_predictor_v1_best.pt`（243,675 字节）
  - `training/outputs/predictor/v1_phase5_en/fim_predictor_v1_last.pt`（722,592 字节，含优化器）
  - `training/outputs/predictor/v1_phase5_en/fim_predictor_v1.onnx`（238,391 字节）
  - `training/outputs/predictor/v1_phase5_en/metrics.json`、`train_log.jsonl`

### 2.3 验证集指标（500 条，全部 synthetic）

| 指标 | FIM Predictor 1.0 (B) | Persistence Baseline | 差值（模型-基线） |
|---|---:|---:|---:|
| 结构化状态 MSE | **0.010496** | 0.065739 | -0.055243 |
| 状态准确率（8 维 \|err\|≤0.15） | **0.89275** | 0.749 | +0.14375 |
| 状态 MAE | 0.066655 | 0.128136 | -0.061481 |
| change_type Acc | **0.998** | 0.112 | +0.886 |
| change_type Macro-F1 | **0.998342** | 0.022382 | +0.97596 |
| component Acc / Macro-F1 | **0.972 / 0.969285** | 0.056 / 0.011785 | — |
| intent Acc / Macro-F1 | **0.996 / 0.995131** | 0.112 / 0.02518 | — |
| 三事件 joint Acc | **0.968** | 0.056 | +0.912 |
| time MAE / RMSE | **0.215397 / 0.265418** | 0.3424 / 0.449711 | -0.127003 / -0.184293 |
| ECE (change_type top-label) | 0.041392 | — | — |
| ECE (joint confidence) | 0.035624 | — | — |

不确定性：`mean_confidence=0.950504`，`mean_uncertainty_score=0.132739`，`uncertainty_flag_rate=0.0`（500 条 val 均未被标记不确定）。说明模型在合成验证集上非常自信且拟合很好；**这不代表真实桌面有效，也不能说明不确定性标记已校准**，需在阶段六真实数据/更困难样本上检查。

### 2.4 推理延迟（CPU 单线程，batch=1，100 次）

| 运行时 | median | P95 | 说明 |
|---|---:|---:|---|
| PyTorch CPU | 1.0804 ms | 1.2733 ms | `model.predict` 所需前向（不含后处理） |
| ONNX Runtime CPU | **0.8962 ms** | 1.3503 ms | `CPUExecutionProvider`，1 线程 |

ONNX 与 PyTorch 输出一致性（同一输入）：`max_abs_diff_overall = 9.5e-07`（future_state 9e-08、change logits 2.4e-07、component 7.2e-07、intent 9.5e-07、time 0、sigma 0、confidence 4.8e-07）。
ONNX 输入契约：`history float32 (B,8,64,64)`、`dt float32 (B,)`、`ui_state float32 (B,48)`；已验证 batch=1 与 batch=2 均可运行，输出形状分别 `[B,8] [B,9] [B,9] [B,8] [B] [B] [B]`。

## 3. 测试

新增 `training/tests/test_predictor_phase5.py`（4 项）：
- `PredictorV1Dataset` 对 synthetic 与 real weak 两种布局的读取、归一化、标签/时间/状态目标形状与范围、来源统计；
- `macro_f1`、`ECE`、`persistence_baseline` 指标行为；
- `run_training` 端到端（2 轮）+ ONNX 一致性 + 拒绝覆盖非空 run_dir + 从 last.pt 断点续训（2 轮→3 轮，日志追加）；
- `export_onnx` 拒绝覆盖已有文件。

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python -m pytest tests/test_predictor_phase5.py -p no:warnings
# 4 passed in 2.10s
.venv/bin/python -m pytest -p no:warnings
# 59 passed in 8.78s
```

## 4. 限制与风险

1. **以上全部为 synthetic 成绩**：合成数据未来帧由场景生成器生成，验证集与训练集分布接近，高指标不能外推到真实 macOS 桌面。真实弱标注目前只有 1 条，未参与本轮训练/评估。
2. **不确定性未校准验证**：synthetic val 上 0% 样本触发 `uncertainty_flag`（阈值 0.55），置信度头虽训练了 joint correctness，但只在简单分布上有效；阶段六需在真实数据上检查误报/漏报与 ECE。
3. **ONNX 输入 `dt` 秩为 1**：`(B,)`；PyTorch 接口兼容 `(B,)` 与 `(B,1)`，但 ONNX 导出契约是 `(B,)`，阶段七接入须按此构造输入。
4. **未做真实测试集、未做跨应用 benchmark**：阶段六任务；测试标签/数据划分未改动。
5. **真实人工标签缺失**：任务书要求真实人工标签与自动标签分开统计；阶段六如需人工标签，需单独录制/标注，不覆盖自动标签。

## 5. 产物清单

- 代码：`training/predictor/dataset_v1.py`、`onnx_v1.py`、`train_v1.py`
- 测试：`training/tests/test_predictor_phase5.py`
- 本地 ignored 产物：`training/outputs/predictor/v1_phase5_en/`（best/last checkpoint、ONNX、metrics.json、train_log.jsonl）、`training/outputs/predictor/v1_phase5_smoke_test/`
- 本轮未修改 FIM v2 原训练流程与已有文件（除 README 测试计数/说明更新）。