# FIM Predictor 1.1 · 250K 长训候选重新校准与发布前审计（修复阶段 7）

- 日期：2026-12-25
- 范围：只验证“长训 250K 候选 + 独立校准”是否达到替换默认 250K 模型的条件；**不替换** `models/fim-predictor-1.1/` 中任何已发布模型或校准文件，不改运行时默认值。
- 数据声明：校准与评估全部使用 `training/data/predictor_temporal_v2_small`（`source=synthetic`、`label_source=synthetic`，train 800 / val 200）；**以下所有数字都是 synthetic 成绩或构造探针结果，不是真实世界准确率**。真实人工标注仍为 **0**。

## 1. 本阶段改动

上一阶段（修复阶段 6）得到长训候选 `training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1_best.pt`（best epoch 13，共 24 轮）。其 changed 时间 MAE 已低于固定常数 0.6，但未校准、置信度虚高，不能发布。

本阶段只把校准脚本参数化，使其可以为候选生成**带独立模型名**的校准文件，避免冒充已发布 250K：

- `training/predictor/calibrate_v1.py` 新增可选参数 `--model-name`（默认仍为 `fim-predictor-1.1-250k`）和 `--stage-label`（默认仍为修复阶段 3 文案）。
- 校准 JSON 的 `model` 写入传入的模型名；报告 Markdown 中的模型路径、模型名改为从报告读取，不再硬编码已发布模型路径。
- 报告限制项中的“时间头仍略差于固定常数”改为中性说明，要求以独立 `fix_audit.py` 的 `time_head` 字段判断，避免对候选写出过期结论。
- 报告结论模板中硬编码的 `joint_acc 0.265` 改为读取本次校准后的实际值（候选为 `0.35`）。
- 新增测试 `training/tests/test_calibration_v1.py::test_calibrate_cli_supports_candidate_model_name_and_stage_label`。
- 未改模型结构、权重、训练数据、标签、数据划分、运行时默认模型或已发布校准文件。

## 2. 候选重新校准

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/calibrate_v1.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1_best.pt \
  --onnx training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1.onnx \
  --out training/outputs/predictor/v1_fix7_250k_time_e50_calibration/fim-predictor-1.1-250k-time-e50.calibration.json \
  --report-dir training/outputs/predictor/v1_fix7_250k_time_e50_calibration/report \
  --model-name fim-predictor-1.1-250k-time-e50 \
  --stage-label "修复阶段7：250K 长训候选重新校准与发布前审计"
```

产物（均为 ignored 新文件，不覆盖旧文件）：

- `training/outputs/predictor/v1_fix7_250k_time_e50_calibration/fim-predictor-1.1-250k-time-e50.calibration.json`（SHA256 `4f0004b17e6ce8d57d2c0023d61effc79ca7872a07a3c65716a81b444891948b`）
- `training/outputs/predictor/v1_fix7_250k_time_e50_calibration/report/report.json`
- `training/outputs/predictor/v1_fix7_250k_time_e50_calibration/report/report.md`

拟合结果：`model=fim-predictor-1.1-250k-time-e50`，7 维 OOD 特征用 synthetic train 800 条拟合（阈值 6.5）；置信度收缩用 synthetic val 确定性奇偶半划分选择（even 0.58、odd 0.56，平均 `shrink=0.57`）。OOD 距离：train max `6.1833`、val max `4.1553`，均无超过阈值 6.5 的样本（train/val 各 0 条）。

## 3. 发布前只读审计（synthetic val n=200，changed n=176）

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/fix_audit.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1_best.pt \
  --onnx training/outputs/predictor/v1_fix6_250k_time_e50/fim_predictor_v1.onnx \
  --out-dir training/outputs/predictor/v1_fix7_250k_time_e50_calibrated_audit \
  --calibration training/outputs/predictor/v1_fix7_250k_time_e50_calibration/fim-predictor-1.1-250k-time-e50.calibration.json
```

产物（ignored 新文件）：`training/outputs/predictor/v1_fix7_250k_time_e50_calibrated_audit/{fix_audit.json,fix_audit.md}`。

### 3.1 与当前默认 250K（已校准）的对照

| 指标 | 默认 250K（10 轮 + 校准） | 长训候选（24 轮 + 校准） |
|---|---:|---:|
| changed 时间 MAE（176 条） | 0.258087 | **0.219616** |
| `beats_best_constant`（常数 0.6=0.251136） | false | **true** |
| `joint_acc` | 0.265 | **0.350** |
| `change_acc` | 0.405 | **0.470** |
| `component_acc` | 0.650 | **0.670** |
| `intent_acc` | 0.505 | **0.595** |
| `state_mse` | 0.026690 | **0.022332** |
| `mean_confidence`（校准后） | 0.224768 | 0.331225 |
| `ECE joint`（校准后，15 箱） | **0.071911** | 0.115013 |
| `uncertainty_flag_rate` | 0.815 | 0.205 |
| `joint_acc_unflagged` | **0.729730** | 0.408805 |
| `joint_acc_flagged` | 0.159509 | 0.121951 |
| `change_acc_unflagged` | **0.918919** | 0.528302 |
| `change_acc_flagged` | 0.288344 | 0.243902 |

候选校准前后：`ECE joint 0.234517 -> 0.115013`，`mean_confidence 0.581097 -> 0.331225`，`uncertainty_flag_rate 0.160 -> 0.205`，`change_acc_unflagged 0.505952 -> 0.528302`。

### 3.2 探针（校准后）

候选探针：

- `blank_gray`：raw conf `0.974866 -> 0.2`，unc `0.102078 -> 0.9`，flag `false -> true`，ood `12.6093`（OOD）
- `real_phase3_sample`：raw conf `0.972651 -> 0.2`，unc `0.093936 -> 0.9`，flag `false -> true`，ood `10.5756`（OOD）
- `random_noise`：conf `0.450448 -> 0.2`，unc `0.60973 -> 0.9`，flag `true -> true`，ood `242.9257`（OOD）
- `val_static_repeat`：conf `0.377771 -> 0.2`，unc `0.577881 -> 0.9`，flag `true -> true`，ood `12.2174`（OOD）
- `val_real_motion_sample`：conf `0.412344 -> 0.235036`，unc `0.51042 -> 0.554747`，flag `false -> false`，ood `1.5615`（分布内）

### 3.3 ONNX 一致性与运行时冒烟

- ONNX 与 PyTorch 最大绝对差：`2.86e-06`（50 个样本）。
- 用 `V1PredictorRuntime(backend="onnx", arch=ARCH_V1_MOTION)` 加载候选 ONNX 与候选校准文件，输入 8 帧纯灰图 `64×64`：校准加载成功，结果 `confidence=0.2`、`confidence_raw=0.975192`、`uncertainty_score=0.9`、`uncertainty_flag=true`、`ood_score=12.6093`、`ood_flag=true`、`calibration_applied=true`、ONNX 延迟 `1.519ms`。说明候选校准能被现有运行时读取并拦截空白探针。

## 4. 结论：候选仍不替换默认 250K

- 已改善：长训候选在 synthetic val 上分类、状态和时间头都优于默认 250K；重新校准后 ECE 从 `0.234517` 降到 `0.115013`，空白、噪声、静止重复、真实弱标注探针全部被 OOD 门控降置信并置 `uncertainty_flag=true`。
- **未达发布条件**：校准后 ECE `0.115013` 仍明显差于默认 250K 的 `0.071911`；未标记不确定的样本比例 `0.205` 远低于默认 250K 的 `0.815`，且未标记样本的 `joint_acc`（`0.408805`）和 `change_acc`（`0.528302`）都显著低于默认 250K（`0.729730` / `0.918919`）。候选在更多样本上保持较高置信，但正确率不足，替换会降低当前保守门控的安全边际。
- 时间头虽有改善（`0.219616`，优于常数 `0.251136`），但预测标准差仅 `0.1047`（目标 `0.2947`），仍是弱信号，不能宣称可靠。
- 因此本阶段**不替换** `models/fim-predictor-1.1/fim-predictor-1.1-250k.{pt,onnx}` 与 `models/fim-predictor-1.1/fim-predictor-1.1-250k.calibration.json`，运行时默认保持原样；候选仅保留在 ignored 输出目录供后续比较。

## 5. 验证与限制

- 回归测试：`runtime/tests services/mobile/tests services/agent/tests` 300 passed, 1 skipped；`training/tests` 90 passed。
- 真实人工标注仍为 **0**，真实独立 Session 测试仍不足；本轮所有结论仅限 synthetic 数据与构造探针，不能宣传为真实世界准确率。
- 本阶段只做候选校准与发布前审计，未进入下一阶段；未改数据/标签/划分，未同时跑多个训练任务，未下载大型模型。
- 待确认下一步：是优先按时间误差选 checkpoint / 时间加权损失继续修 250K，还是先做真实数据采集与人工标注，或推进 P1-4 小时级真实长跑。确认前不进入下一阶段。
