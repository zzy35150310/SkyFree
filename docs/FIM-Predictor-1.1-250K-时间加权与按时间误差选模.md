# FIM Predictor 1.1 · 250K 时间加权与按时间误差选模（修复阶段 8）

- 日期：2026-12-25
- 范围：针对最终审查 P0-4（250K 时间头不可靠）继续修复训练目标与最佳 checkpoint 选择；不改默认运行时模型、默认校准文件、数据、标签或数据划分。
- 数据声明：训练、验证、校准与评估全部使用 `training/data/predictor_temporal_v2_small`（`source=synthetic`、`label_source=synthetic`，train 800 / val 200）；**以下所有数字都是 synthetic 成绩或构造探针，不是真实世界准确率**。真实人工标注仍为 **0**。

## 1. 问题与改动

前两阶段发现：默认 250K 的 changed 时间 MAE 为 `0.258087`（差于常数 0.6 的 `0.251136`）；长训候选虽然降到 `0.219616`，但 best 仍按总 `val_loss` 选择，训练日志中时间更好的轮次未被保存。

本阶段只给 `training/predictor/train_v1.py` 增加**可选**训练配置，默认值保持旧行为：

- `--time-weight`（默认 `1.0`）：时间 smooth-L1 损失权重。
- `--time-changed-only`（默认关闭）：只在 `change_type != 0` 的样本上计算时间损失与 `time_sigma` NLL；避免 24 条不变样本的 `time=1.0` 把时间头拉向常数。
- `--checkpoint-metric {val_loss,time_mae_changed}`（默认 `val_loss`）：可改为按 synthetic val 的 changed 时间 MAE 选 best checkpoint。
- `evaluate()` 新增 `time_mae_changed` 指标；训练日志新增 `score / best_score / score_metric`；`last.pt` 持久化 `best_score / best_score_metric`，断点续训沿用同一选模指标。
- 新增测试：`training/tests/test_predictor_phase5.py` 中 CLI 选项测试与 `time_changed_only + time_mae_changed` 训练测试。

## 2. 小规模冒烟（先跑通）

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py \
  --variant motion_250k \
  --run-dir outputs/predictor/v1_fix8_smoke_time_obj \
  --train-dirs data/predictor_temporal_v2_small \
  --val-dirs data/predictor_temporal_v2_small \
  --epochs 3 --batch-size 32 --seed 42 --patience 5 --threads 2 \
  --max-train-samples 64 --max-val-samples 32 \
  --time-weight 3.0 --time-changed-only \
  --checkpoint-metric time_mae_changed --no-onnx --latency-iters 10
```

结果：正常完成 3 轮，`best_epoch=2`，`val_time_mae=0.308715`，无报错。该冒烟仅用于确认新参数、损失分支、日志与选模链路可运行，样本太少，不作为效果结论。产物：`training/outputs/predictor/v1_fix8_smoke_time_obj/metrics.json`。

## 3. 250K 正式候选训练

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py \
  --variant motion_250k \
  --run-dir outputs/predictor/v1_fix8_250k_time_obj_e50 \
  --train-dirs data/predictor_temporal_v2_small \
  --val-dirs data/predictor_temporal_v2_small \
  --epochs 50 --batch-size 64 --seed 42 --patience 10 --threads 2 \
  --time-weight 3.0 --time-changed-only \
  --checkpoint-metric time_mae_changed \
  --onnx-iters 100 --latency-iters 100
```

结果：跑满 50 轮（未触发 early stop），`best_epoch=45`，`best_score=0.064315`，`best_val_loss=3.736186`，50 轮总训练耗时 `346.5s`（CPU，2 threads）。产物（全新 ignored 目录，不覆盖任何已有文件）：

- `training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1_best.pt`（SHA256 `2f1c4334198f2497814b95fe60c8ea713e6ffe03a72b48f8f5f52bfd95892647`）
- `training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1.onnx`（SHA256 `25dff8a4442dbfe119da900badeb074db2ba07bdee387ecda3227294d5343fa0`）
- `training/outputs/predictor/v1_fix8_250k_time_obj_e50/metrics.json`
- `training/outputs/predictor/v1_fix8_250k_time_obj_e50/train_log.jsonl`

## 4. 校准与只读审计（synthetic val n=200，changed n=176）

校准命令：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/calibrate_v1.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1_best.pt \
  --onnx training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1.onnx \
  --out training/outputs/predictor/v1_fix8_250k_time_obj_e50_calibration/fim-predictor-1.1-250k-time-obj-e50.calibration.json \
  --report-dir training/outputs/predictor/v1_fix8_250k_time_obj_e50_calibration/report \
  --model-name fim-predictor-1.1-250k-time-obj-e50 \
  --stage-label "修复阶段8：250K 时间加权与按时间误差选模"
```

校准产物：`training/outputs/predictor/v1_fix8_250k_time_obj_e50_calibration/fim-predictor-1.1-250k-time-obj-e50.calibration.json`（SHA256 `ffe1e960c9801a5ce25dbf3d0d015d2163a3beebf90a2c199fa23ad36abb7d71`，`shrink=0.54`，even `0.55` / odd `0.52`）。

审计命令：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/fix_audit.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1_best.pt \
  --onnx training/outputs/predictor/v1_fix8_250k_time_obj_e50/fim_predictor_v1.onnx \
  --out-dir training/outputs/predictor/v1_fix8_250k_time_obj_e50_calibrated_audit \
  --calibration training/outputs/predictor/v1_fix8_250k_time_obj_e50_calibration/fim-predictor-1.1-250k-time-obj-e50.calibration.json
```

审计产物：`training/outputs/predictor/v1_fix8_250k_time_obj_e50_calibrated_audit/{fix_audit.json,fix_audit.md}`。

### 4.1 三版对照（全部 synthetic val + 各自独立校准）

| 指标 | 默认 250K（10 轮 + 校准） | 阶段 7 长训候选（+校准） | 阶段 8 时间目标候选（+校准） |
|---|---:|---:|---:|
| `joint_acc` | 0.265 | 0.350 | **0.440** |
| `change_type_acc` | 0.405 | 0.470 | **0.550** |
| `component_acc` | 0.650 | 0.670 | **0.710** |
| `intent_acc` | 0.505 | 0.595 | **0.640** |
| `state_mse` | 0.026690 | **0.022332** | 0.026485 |
| changed `time_mae`（176 条） | 0.258087 | 0.219616 | **0.064315** |
| 全部 200 条 `time_mae` | 0.262725 | 0.230720 | **0.151786** |
| 常数 0.6 MAE（changed） | 0.251136 | 0.251136 | 0.251136 |
| `beats_best_constant` | false | true | **true** |
| 校准后 `mean_confidence` | 0.224768 | 0.331225 | 0.460551 |
| 校准后 `ECE joint` | **0.071911** | 0.115013 | 0.217124 |
| 校准后 `uncertainty_flag_rate` | 0.815 | 0.205 | 0.005 |
| 校准后 `joint_acc_unflagged` | **0.729730** | 0.408805 | 0.442211 |
| 校准后 `change_acc_unflagged` | **0.918919** | 0.528302 | 0.552764 |

时间头细节（changed 176 条）：

- 目标只取 5 个离散值：`0.2`(38)、`0.4`(28)、`0.6`(36)、`0.8`(31)、`1.0`(43)。
- 预测均值/标准差 `0.603962 / 0.287950`，目标均值/标准差 `0.614773 / 0.294665`；对比默认 250K 预测标准差 `0.074643`。
- 误差 `median=0.049297`、`p90=0.146107`、`max=0.411170`；`err<=0.05` 占 `0.505682`，`err<=0.1` 占 `0.8125`，`err<=0.2` 占 `0.948864`。
- 各目标均值：`0.2 -> 预测均值 0.207`、`0.4 -> 0.386`、`0.6 -> 0.616`、`0.8 -> 0.813`、`1.0 -> 0.935`。
- **限制**：24 条 `change_type=none` 样本的时间目标为 `1.0`，但 changed-only 时间损失训练后这些样本的时间预测均值只有 `0.206759`（范围 `0.077181–0.405363`）。因此全部 200 条的 `time_mae=0.151786` 主要由这 24 条贡献；运行时如果对 `change_type=none` 仍显示 `time_to_change`，会出现“无变化但约 0.21s”的语义不一致，发布前需处理。该修复显著、但只证明 synthetic 数据里的时间规律可学，不代表真实屏幕可预测。

### 4.2 探针与运行时冒烟

- 探针（校准后）：`blank_gray` `0.995574 -> 0.2`、unc `0.9`、flag true、ood `12.6093`；`random_noise` `0.788342 -> 0.2`、flag true、ood `242.9257`；`val_static_repeat` `0.725218 -> 0.2`、flag true、ood `12.2174`；`real_phase3_sample` `0.995356 -> 0.2`、flag true、ood `10.5756`；`val_real_motion_sample` `0.837166 -> 0.45207`、flag false、ood `1.5615`。
- ONNX 与 PyTorch 最大绝对差 `9.73e-06`；ONNX CPU 中位 / P95 延迟 `1.7816 / 2.2418ms`，PyTorch 中位 / P95 `2.0623 / 2.6195ms`。
- 用 `V1PredictorRuntime(backend="onnx", arch=ARCH_V1_MOTION)` 加载候选 ONNX 与候选校准，输入 8 帧纯灰图：校准加载成功，`confidence=0.2`、`confidence_raw=0.995506`、`uncertainty_flag=true`、`ood_flag=true`、`calibration_applied=true`、ONNX 延迟 `1.46ms`。

## 5. 结论：时间头取得明显改善，但候选仍不发布

- 已解决/大幅改善：changed 时间 MAE 从默认 `0.258087` 降到 `0.064315`，预测标准差从 `0.074643` 升到 `0.287950`；分类指标也同步提升（`joint_acc 0.265 -> 0.440`，`change_type_acc 0.405 -> 0.550`）。
- **未达发布条件**：候选未校准 ECE 为 `0.412871`、`mean_confidence=0.852871`、`uncertainty_flag_rate=0.0`；现有校准（shrink 0.54，even 0.55 / odd 0.52，未到网格下限 0.5）后 ECE 仍 `0.217124`，远差于默认 250K 的 `0.071911`，且 `uncertainty_flag_rate=0.005` 只标记了 1/200 个样本，保守门控基本失效。说明训练更充分后置信度头过拟合，单一全局线性收缩不足以把它拉回可靠区间，需要分段/保序校准、重新训练置信度头或加强正则。
- 因此本阶段**不替换** `models/fim-predictor-1.1/` 中的默认 250K 模型、ONNX 与校准文件，运行时默认保持原样；候选与校准只保存在 ignored 输出目录。
- 另有语义问题：`change_type=none` 的时间预测被改到约 0.21s，发布前需决定是否在 `none` 时规范化为 1.0 或忽略时间显示。

## 6. 验证与限制

- 回归测试：`runtime/tests services/mobile/tests services/agent/tests` 300 passed, 1 skipped；`training/tests` 93 passed。
- 真实人工标注仍为 **0**，真实独立 Session 测试仍不足；所有结论仅限 synthetic 数据与构造探针，不能宣传为真实世界准确率。
- 本阶段只推进训练目标与选模修复，未进入下一阶段；未改数据/标签/划分，未同时跑多个训练任务，未下载大型模型。
- 待确认下一步：优先改进置信度校准（分段/保序校准或重新训练置信度头）验证该候选能否安全发布，还是先处理 `change_type=none` 时间语义，或推进 P1-4 小时级真实长跑。确认前不进入下一阶段。
