# FIM Predictor 1.1-250K 修复阶段 9：长训过拟合诊断与 `val_loss` 选模

- 日期：2026-12-25
- 任务书：`/Users/zzy/Desktop/SkyFree-FIM-豆包任务书.md`
- 项目目录：`/Users/zzy/Desktop/code/thunder-agent`
- 本阶段性质：**只读诊断 + 新目录实验 + 可选训练/校准工具**；不替换默认 250K 模型、ONNX、校准文件与运行时，不改数据、标签或划分。
- 数据口径：本报告所有指标均来自 **synthetic `predictor_temporal_v2_small`**（train 800 / val 200，session 隔离）；真实弱标注仅 1 条且 `split=train`；**真实人工标注 = 0**。以下数字不是真实世界准确率。

## 1. 触发时的问题

阶段 8 候选（`v1_fix8_250k_time_obj_e50`，按 `time_mae_changed` 选模，best epoch 45）在 synthetic val 上 changed 时间 MAE 好到 `0.064315`，但：

- 未校准 `mean_confidence=0.852871`、joint ECE `0.412871`；
- 校准后 joint ECE 仍 `0.217124`、`uncertainty_flag_rate=0.005`（仅 1/200）；
- 默认 250K 校准后 ECE `0.071911`、flag rate `0.815`，因此阶段 8 候选不能替换默认模型。

本阶段先验证「置信度校准失败是否源于 50 轮长训过拟合」，再测试正则化与选模指标。

## 2. 诊断：train/val 拟合差距

复现命令（三个 checkpoint 分别执行，输出到新目录 `training/outputs/predictor/v1_fix9_gap_probe/`）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
training/.venv/bin/python training/predictor/gap_probe_v1.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint models/fim-predictor-1.1/fim-predictor-1.1-250k.pt \
  --out training/outputs/predictor/v1_fix9_gap_probe/default.json
```

（`fix8` 指向 `training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1_best.pt`；`fix9_valloss` 指向 `training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/fim_predictor_v1_best.pt`。）

| 模型 | train joint_acc | val joint_acc | gap | train conf | val conf |
|---|---:|---:|---:|---:|---:|
| 默认 250K（10 轮） | 0.43625 | 0.265 | 0.171 | 0.403 | 0.401 |
| 阶段 8 候选（50 轮，time 选模） | 0.96875 | 0.440 | 0.529 | 0.912 | 0.853 |
| 阶段 9 `val_loss` 候选（30 轮） | 0.76125 | 0.435 | 0.326 | 0.700 | 0.676 |

证据文件：`training/outputs/predictor/v1_fix9_gap_probe/{default,fix8,fix9_valloss}.json`。

结论：阶段 8 的 50 轮候选在 train 上 joint 已达 0.96875、置信度中位约 0.93，而 val joint 仅 0.44，说明是**训练集记忆/过拟合**，不是单纯校准曲线拟合失败；直接把 val 当独立测试会掩盖这一点。

## 3. 代码改动（不改变默认行为）

1. `training/predictor/train_v1.py`
   - `_loss_terms` 新增 `label_smoothing`（三路 CE 可选平滑）；
   - `run_training` 新增 `dropout`、`label_smoothing`、`input_noise`，配置写入 `metrics.json`；
   - 训练循环每 epoch 用确定性 `torch.Generator().manual_seed(seed*100003+epoch)` 对 `batch["history"]` 加高斯噪声并 clamp `[-1, 1]`（仅训练，验证不加）；
   - 默认 `dropout` 沿用模型默认、`label_smoothing=0.0`、`input_noise=0.0`，旧行为不变。
2. `training/predictor/calibrate_v1.py`
   - 新增 `fit_uncertainty_threshold`：确定性奇偶半划分，分别在两半上按目标标记率选阈值，再取平均；
   - 新 CLI：`--uncertainty-threshold-policy {fixed,target-flag}`（默认 `fixed` 保持 0.58）、`--target-flag-rate`（默认 0.4）。
3. `training/predictor/gap_probe_v1.py`
   - 只读诊断脚本，输出 synthetic train/val 的 joint/change 准确率、置信度、不确定分数与标记率。

测试：`training/.venv/bin/python -m pytest -q training/tests` → **98 项通过**（原 96 项 + 新增 2 项阈值策略测试；训练侧测试不含运行时/安卓）。

## 4. 实验

### 4.1 小规模冒烟（仅验证链路）

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py --variant motion_250k \
  --run-dir outputs/predictor/v1_fix9_smoke_reg \
  --train-dirs data/predictor_temporal_v2_small --val-dirs data/predictor_temporal_v2_small \
  --epochs 3 --batch-size 32 --seed 42 --patience 5 --threads 2 \
  --max-train-samples 64 --max-val-samples 32 \
  --time-weight 3.0 --time-changed-only --checkpoint-metric time_mae_changed \
  --dropout 0.3 --label-smoothing 0.08 --input-noise 0.02 --weight-decay 1e-3 --no-onnx
```

结果：3 轮跑通，best epoch 0，val joint 0.0、`time_mae_changed=0.307951`。样本仅 64/32，**不作效果结论**。产物：`training/outputs/predictor/v1_fix9_smoke_reg/`。

### 4.2 强正则化正式实验（失败配置，保留为负结果）

命令：同 4.1 但 `--run-dir outputs/predictor/v1_fix9_250k_reg_e30 --epochs 30 --batch-size 64 --patience 10`，去掉样本上限与 `--no-onnx`。

结果：请求 30 轮，实际 **11 轮早停**（patience 10）；best epoch **0**；`val_loss=6.154912`、`val joint_acc=0.060`、`time_mae=0.26955`、`time_mae_changed=0.257247`（常数基线 `0.251136`）。

结论：`dropout=0.3 + label_smoothing=0.08 + input_noise=0.02 + weight_decay=1e-3` 对该 250K 模型**过强**，时间头/分类头没学起来，不是可用候选。产物：`training/outputs/predictor/v1_fix9_250k_reg_e30/`。

### 4.3 正式候选：保持默认正则化，按 `val_loss` 选模（30 轮）

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py --variant motion_250k \
  --run-dir outputs/predictor/v1_fix9_250k_timeobj_valloss_e30 \
  --train-dirs data/predictor_temporal_v2_small --val-dirs data/predictor_temporal_v2_small \
  --epochs 30 --batch-size 64 --seed 42 --patience 10 --threads 2 \
  --time-weight 3.0 --time-changed-only --checkpoint-metric val_loss \
  --onnx-iters 100 --latency-iters 100
```

结果（文件：`training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/`）：

- 跑满 30 轮，`best_epoch=21`，`best_val_loss=3.095716`；
- val：`joint_acc=0.435`、`change_type_acc=0.515`、`component_acc=0.730`、`intent_acc=0.620`、`state_mse=0.022634`；
- 时间：全部 `time_mae=0.174516`、changed（n=176）`time_mae_changed=0.095271`，优于最佳常数 `0.251136`；
- 未校准：`mean_confidence=0.676199`、joint ECE `0.248648`、change-type ECE `0.113201`；
- ONNX：`max_abs_diff_overall=1.43e-06`；ONNX CPU median `2.3052 ms`、P95 `2.6442 ms`；PyTorch CPU median `2.3997 ms`；
- 文件 SHA256：best pt `875e6c4729d6529b72f220546ac44f73767f9dc653bd68ad37fb9b0047380c42`；ONNX `836fc37383f49a14268da627fdc4e2d19241d7fd65d53918caedb09a14a1f7b3`。

## 5. 独立校准与发布前审计

### 5.1 固定阈值 0.58 校准（对照）

产物：`training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30_calibration/`（校准 JSON SHA256 `32532e7583024e465a0a7ea8d386f6044541cb4c33733f0330bc055f752dec11`）。

- `shrink=0.70`（even 0.71 / odd 0.69）；校准后 joint ECE `0.153851`、mean conf `0.473339`；
- 但 `uncertainty_flag_rate=0.04`（仅 8/200），阈值 0.58 对该候选过高。

### 5.2 目标标记率策略重新校准（正式候选校准）

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/calibrate_v1.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/fim_predictor_v1_best.pt \
  --onnx training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/fim_predictor_v1.onnx \
  --out training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30_calibration_targetflag/fim-predictor-1.1-250k-time-valloss-e30.calibration.json \
  --report-dir training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30_calibration_targetflag/report \
  --model-name fim-predictor-1.1-250k-time-valloss-e30 \
  --stage-label "修复阶段9：250K 时间目标按 val_loss 选模与目标标记率阈值" \
  --uncertainty-threshold-policy target-flag --target-flag-rate 0.4
```

校准参数（SHA256 `3c512bcd1b735dd366cefb5937fd96c07da6a40fca85926ef5613d637ed6e50d`）：

- `shrink=0.70`；`uncertainty_threshold=0.427`（even 0.420 / odd 0.435，目标 flag rate 0.40）；
- OOD：7 维 Mahalanobis，阈值 6.5，train 800 拟合；val OOD max 4.1553，0 条超阈值；构造的空白、随机噪声、静止重复、真实弱标注探针全部 `ood_flag=true`；
- synthetic val 校准后（n=200）：
  - joint acc `0.435`、change acc `0.515`、mean conf `0.473339`；
  - joint ECE `0.153851`、mean uncertainty score `0.398377`；
  - `uncertainty_flag_rate=0.405`；
  - `joint_acc_unflagged=0.613445`、`joint_acc_flagged=0.172840`；
  - `change_acc_unflagged=0.697479`、`change_acc_flagged=0.246914`。

### 5.3 独立审计

```bash
cd /Users/zzy/Desktop/code/thunder-agent
training/.venv/bin/python training/predictor/fix_audit.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/fim_predictor_v1_best.pt \
  --onnx training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/fim_predictor_v1.onnx \
  --out-dir training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30_calibrated_targetflag_audit \
  --real-dir training/data/predictor_real_phase3 \
  --baseline-checkpoint models/fim-predictor-1.1/fim-predictor-1.1-250k.pt \
  --calibration training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30_calibration_targetflag/fim-predictor-1.1-250k-time-valloss-e30.calibration.json
```

审计输出：`training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30_calibrated_targetflag_audit/{fix_audit.json,fix_audit.md}`。

- `time_head`：n_changed=176，target mean `0.614773`、pred mean `0.596110`，MAE `0.095271`，`const_0.6_mae=0.251136`，`beats_best_constant=true`；
- ONNX parity max diff `1.43e-06`；
- 校准后 val 指标与 5.2 一致；探针全部被标记为不确定。

## 6. 与默认模型、阶段 8 候选对比

| 指标 | 默认 250K | 阶段 8 候选（50 轮） | 阶段 9 候选（30 轮，val_loss 选模） |
|---|---:|---:|---:|
| val joint_acc | 0.265 | 0.440 | 0.435 |
| val changed time MAE | 0.258087 | 0.064315 | 0.095271 |
| 校准后 joint ECE | **0.071911** | 0.217124 | 0.153851 |
| 校准后 flag rate | 0.815 | 0.005 | 0.405 |
| joint_acc_unflagged | — | 0.442211 | 0.613445 |
| train/val joint gap | 0.171 | 0.529 | 0.326 |
| 是否替换默认 | — | 否 | **否** |

阶段 9 候选相对默认：joint acc `0.265 → 0.435`、time MAE `0.262725 → 0.174516`、changed time MAE `0.258087 → 0.095271` 明显更好；但校准后 ECE `0.153851` 仍差于默认 `0.071911`，且真实人工标注为 0，**不满足替换默认 250K 的发布门槛**。

## 7. 仍存在的问题

1. **真实数据缺口**：真实人工标注 0；`training/data/predictor_real_phase3` 唯一真实弱标注样本 `phase3-real-01-000010`（`source=real_desktop`、`label_source=weak_label`、`split=train`、`label_confidence=0.55`）不是 held-out，不能当真实测试。
2. **时间语义**：候选在 `change_type=none` 的 24 条 synthetic val 样本上预测时间均值 `0.2443`（中位 `0.2341`），而目标语义为 `1.0`（1 秒内无变化）；`time_changed_only` 训练下这一语义仍不一致。本阶段未改运行时，也未做归一化。
3. **校准口径**：`shrink` 与阈值仍是在 synthetic val 的确定性奇偶半集上选择；不是独立外部测试集。
4. **失败的正则化方向**：强 dropout/noise/label smoothing 使时间头学不起来；后续若要抑制过拟合，需要更温和的配置或架构/数据层面改动，不能直接沿用 4.2 配置。
5. **默认 250K 的 P0-4 仍未关闭**：默认模型 changed time MAE 仍差于常数基线；阶段 9 候选虽优于默认，但因 ECE 与真实数据缺口暂不替换。

## 8. 本阶段边界与待确认

- 未替换：`models/fim-predictor-1.1/fim-predictor-1.1-250k.{pt,onnx}`、默认校准 JSON、`MODEL_CARD.md`、`manifest.json`、`SHA256SUMS.txt`、运行时与安卓交付均未改。
- 未删除/覆盖任何旧产物；阶段 9 新产物均在 ignored 目录。
- 下一步请确认优先级：① 继续改进校准（train 拟合 / 分段 / 概率校准）；② 处理 `change_type=none` 时间语义并决定是否在运行时空变化时固定为 1.0；③ 先补真实人工标注；④ 用更温和正则化做选模复验。用户确认前不进入下一阶段。