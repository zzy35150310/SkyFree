# FIM Predictor 1.1 · 250K 时间头长训验证（修复阶段 6）

- 日期：2026-12-25
- 范围：只处理最终审查遗留的 **P0-4 时间头不可靠** 在默认 250K 档位上的复现与候选修复；不改运行时默认模型、不改校准文件、不改数据/标签/划分。
- 数据声明：训练和验证全部来自 `training/data/predictor_temporal_v2_small`（`source=synthetic`、`label_source=synthetic`，train 800 / val 200）；**全部数字都是 synthetic 成绩，不是真实世界准确率**。真实人工标注仍为 0。

## 1. 问题复现（当前默认 250K 模型）

当前发布到 `models/fim-predictor-1.1/fim-predictor-1.1-250k.{pt,onnx}` 的 250K 模型是用 10 轮容量筛选得到的（`training/outputs/predictor/capacity_screen_250k_e10`），时间头在 176 条 changed synthetic val 上：

| 指标 | 数值 |
|---|---:|
| `time_mae`（全部 200 条） | 0.262725 |
| `time_mae`（176 条 changed） | **0.258087** |
| changed 预测均值 / 标准差 | 0.631605 / 0.074643 |
| changed 目标均值 / 标准差 | 0.614773 / 0.294665 |
| 固定常数 0.6 的 MAE | **0.251136** |
| `beats_best_constant` | **false** |

结论：当前默认 250K 模型的时间头仍接近常数输出，比固定 0.6 还差，P0-4 在 250K 上仍未解决。

复现命令：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python - <<'PY'
import sys, numpy as np, torch
sys.path.insert(0, '.')
from predictor.model_v1 import load_checkpoint
from predictor.dataset_v1 import PredictorV1Dataset
from torch.utils.data import DataLoader
m, _ = load_checkpoint('../models/fim-predictor-1.1/fim-predictor-1.1-250k.pt')
ds = PredictorV1Dataset(['data/predictor_temporal_v2_small'], split='val')
out, tgt, ct = [], [], []
with torch.no_grad():
    for b in DataLoader(ds, batch_size=64, shuffle=False):
        o = m(b['history'], dt=b['dt'], ui_state=b['ui_state'])
        out.append(o['time'].numpy()); tgt.append(b['time'].numpy()); ct.append(b['change_type'].numpy())
pred, tgt, ct = np.concatenate(out), np.concatenate(tgt), np.concatenate(ct)
ch = ct != 0
print(len(pred), len(tgt[ch]), float(np.mean(np.abs(pred - tgt))),
      float(np.mean(np.abs(pred[ch] - tgt[ch]))),
      float(np.mean(np.abs(0.6 - tgt[ch]))))
PY
```

## 2. 候选修复：250K 从 10 轮延长到最多 50 轮

只改了训练轮数/早停参数，**没有改模型结构、数据、标签或划分**，输出到全新 ignored 目录，不覆盖任何已有 checkpoint：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py \
  --variant motion_250k \
  --run-dir outputs/predictor/v1_fix6_250k_time_e50 \
  --train-dirs data/predictor_temporal_v2_small \
  --val-dirs data/predictor_temporal_v2_small \
  --epochs 50 --batch-size 64 --seed 42 --patience 10 --threads 2 \
  --onnx-iters 100 --latency-iters 100
```

实际运行结果：best epoch `13`，共跑 `24` 轮后 early stop，`best_val_loss=3.509656`，24 轮总训练时间 `164.79s`（CPU，2 threads），参数量 `251,453`。产物：

- `training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1_best.pt`
- `training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1.onnx`
- `training/outputs/predictor/v1_fix6_250k_time_e50/metrics.json`
- `training/outputs/predictor/v1_fix6_250k_time_e50/train_log.jsonl`

只读审计：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/fix_audit.py \
  --data-dir data/predictor_temporal_v2_small \
  --checkpoint outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1_best.pt \
  --onnx outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1.onnx \
  --out-dir outputs/predictor/v1_fix6_250k_time_e50_audit
```

审计产物：

- `training/outputs/predictor/v1_fix6_250k_time_e50_audit/fix_audit.json`
- `training/outputs/predictor/v1_fix6_250k_time_e50_audit/fix_audit.md`

## 3. 对比（全部 synthetic val，n=200；changed n=176）

| 指标 | 默认 250K（10 轮） | 长训候选 250K（best epoch 13，共 24 轮） |
|---|---:|---:|
| 参数量 | 251,453 | 251,453 |
| changed `time_mae` | 0.258087 | **0.219616** |
| changed 预测均值 / 标准差 | 0.631605 / 0.074643 | 0.625598 / 0.104698 |
| 固定常数 0.6 MAE | 0.251136 | 0.251136 |
| `beats_best_constant` | false | **true** |
| 全部 200 条 `time_mae` | 0.262725 | **0.230720** |
| `joint_acc` | 0.265 | **0.350** |
| `change_type_acc` | 0.405 | **0.470** |
| `component_acc` | 0.650 | **0.670** |
| `intent_acc` | 0.505 | **0.595** |
| `state_mse` | 0.026690 | **0.022332** |
| `ece_joint_confidence` | 0.167297 | 0.234517 |
| `mean_confidence` | 0.401371 | 0.581097 |
| `uncertainty_flag_rate` | 0.765 | 0.160 |
| ONNX 与 PyTorch 最大绝对差 | 6.0e-07（容量阶梯记录） | 1.43e-06 |
| ONNX CPU 中位 / P95 延迟 | 1.9817 / 2.9671ms | 1.9671 / 2.5877ms |

说明：

- 在 176 条 changed synthetic val 上，长训候选时间 MAE 从 `0.258087` 降到 `0.219616`，首次低于固定常数 0.6 的 `0.251136`（约低 12.5%）；预测标准差从 `0.0746` 提升到 `0.1047`，但仍明显低于目标标准差 `0.2947`，**时间头只有弱信号，尚不能宣称可靠**。
- 训练日志显示 epoch 23 的时间 MAE 已到 `0.188674`，但该轮 `val_loss=3.934001` 高于 best，未被保存，且 `ece_joint_confidence=0.383729`、`uncertainty_flag_rate=0.005`；当前 best 仍按 `val_loss` 选择，没有单独按时间误差选 checkpoint。
- 长训候选**没有重新校准**：`ece_joint_confidence` 从 `0.167297` 变差到 `0.234517`，空白探针 `blank_gray` 置信度 `0.974866`、真实弱标注单样本 `0.972651` 且均 `uncertainty_flag=false`。因此它**不能直接替换** `models/fim-predictor-1.1/fim-predictor-1.1-250k.{pt,onnx}` 及现有校准文件。

## 4. 本轮文件变更

- 新增本报告 `docs/FIM-Predictor-1.1-250K-时间头长训验证.md`。
- 新增 ignored 训练/审计产物（见上）；未修改任何既有代码、模型权重、校准文件、数据、标签或数据划分。
- 未启动多个训练任务，训练帧仍为 JPEG + `seq/*.npy`，未下载大型模型。

## 5. 限制与待确认

- 真实人工标注仍为 **0**，真实独立 Session 仍不足；本轮结论全部仅限 synthetic 数据。
- 未改运行时默认 250K 模型；未做候选模型的校准、未做 1M 参数档/新架构、未做小时级真实长跑。
- 请确认下一步：是否对长训候选做重新校准并评估是否替换默认 250K；或改成按时间误差加权/选 checkpoint；或先做真实数据采集与人工标注。确认前不进入下一阶段。