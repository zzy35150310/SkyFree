# FIM Predictor 1.1-250K · OOD 与置信度校准（修复阶段 3）

日期：2026-12-25
阶段：只推进 P0-3（空白/静止/真实静态画面高置信误报、ECE 偏高）的 **OOD + 置信度校准**，不进入下一阶段。

## 1. 本轮交付

| 产物 | 路径 | 说明 |
|---|---|---|
| 校准模块（纯 numpy 后处理） | `runtime/fim_calibration_v1.py` | 7 维帧统计 Mahalanobis OOD + 置信度收缩；Torch/ONNX 共用 |
| 校准文件（新增，不覆盖旧文件） | `models/fim-predictor-1.1/fim-predictor-1.1-250k.calibration.json` | SHA256 `2a500e359761c4d124624806a3a5f370a40b453c6428342f3f521d74c6378312` |
| 校准拟合脚本 | `training/predictor/calibrate_v1.py` | 只读 synthetic 数据；拒绝覆盖已有输出 |
| 校准拟合报告（ignored） | `training/outputs/predictor/v1_fix3_calibration_250k/{report.json,report.md}` | 校准前后对比、OOD 统计、探针表 |
| 校准后审计报告（ignored） | `training/outputs/predictor/v1_fix3_calibrated_250k_audit/{fix_audit.json,fix_audit.md}` | 用 `fix_audit.py --calibration` 复评 |
| 运行时接入 | `runtime/fim_predictor_v1.py` | 默认 250K 自动加载同名校准文件；校准失败不阻断推理 |
| 审计脚本扩展 | `training/predictor/fix_audit.py` | 新增 `--calibration` 可选参数，输出校准后指标与探针 |
| 模型卡补充（新增文件） | `models/fim-predictor-1.1/CALIBRATION.md` | 说明校准文件绑定、方法、限制 |

未修改：既有 `*.pt` / `*.onnx`、`manifest.json`、`SHA256SUMS.txt`、`MODEL_CARD.md`、任何数据标签或 train/val 划分。

## 2. 方法

- **输入 OOD 检测**：从归一化历史帧 `(8, 64, 64)` 提取 7 维统计：
  `[mean, std, mean_abs_frame_diff, max_abs_frame_diff, mean_abs_dx, mean_abs_dy, saturated_frac]`。
- 用 synthetic `train`（800 条）拟合均值与协方差（`+1e-6 I` 正则），计算 Mahalanobis 距离；阈值固定 `6.5`。
  - train 距离：p95 `3.8114`、p99 `4.5737`、max `6.1833`，超过 6.5 的样本 `0`；
  - val 距离：p95 `3.3572`、p99 `3.8888`、max `4.1553`，超过 6.5 的样本 `0`。
- **OOD 门控**：`ood_score > 6.5` 时，`confidence <= 0.2`、`uncertainty_score >= 0.9`、`uncertainty_flag=true`。
- **分布内置信度收缩**：`confidence' = shrink * confidence`，`uncertainty_score' = clip(uncertainty_score + 0.25*(confidence-confidence'), 0, 1)`，`uncertainty_threshold=0.58`。
  - 收缩系数用 synthetic val 确定性奇偶半划分选择：even 半集最佳 `0.58`，odd 半集最佳 `0.54`，取平均 `0.56`；未改动任何数据划分文件。

## 3. 合成验证集（synthetic val，n=200）

| 指标 | 校准前 | 校准后 |
|---|---:|---:|
| joint_acc | 0.265 | 0.265 |
| change_acc | 0.405 | 0.405 |
| mean_confidence | 0.401371 | 0.224768 |
| ECE joint（15 bins） | 0.167297 | **0.071911** |
| mean_uncertainty_score | 0.574665 | 0.618816 |
| uncertainty_flag_rate | 0.765 | 0.815 |
| joint_acc_unflagged / flagged | 0.617021 / 0.156863 | 0.729730 / 0.159509 |
| change_acc_unflagged / flagged | 0.808511 / 0.281046 | 0.918919 / 0.288344 |

解释：校准没有改变模型预测类别，因此 `joint_acc` / `change_acc` 不变；ECE 从 `0.167297` 降到 `0.071911`，未标记样本的 `joint_acc` 从 `0.617021` 升到 `0.729730`。**全部是 synthetic 数字，不是真实世界准确率。**

## 4. 探针（空白 / 静止 / 噪声 / 真实弱标注）

| 探针 | 原始 conf | 校准 conf | raw flag | 校准 flag | OOD 距离 | ood_flag |
|---|---:|---:|---|---|---:|---|
| blank_gray（纯灰 128） | 0.916715 | 0.2 | false | **true** | 12.6093 | **true** |
| random_noise | 0.305712 | 0.171199 | true | true | 242.9257 | **true** |
| val_static_repeat（静止重复 8 帧） | 0.297266 | 0.166469 | true | true | 12.2174 | **true** |
| val_real_motion_sample（synthetic val 正常样本） | 0.329106 | 0.184299 | true | true | 1.5615 | false |
| real_phase3_sample（真实弱标注，仅 1 条） | 0.912686 | 0.2 | false | **true** | 10.5756 | **true** |

结果：此前 P0-3 中“空白画面 / 真实弱标注样本高置信且未被标记”的两个探针，现在都被 OOD 门控拦截（置信度 `<= 0.2`，`uncertainty_flag=true`）。正常 synthetic 验证样本不会被 OOD 门控误伤（200 条 val 全部 `ood_score <= 4.1553`）。

## 5. 运行时接入与安全边界

- 默认 250K 运行时（`V1PredictorRuntime()`）自动加载 `models/fim-predictor-1.1/fim-predictor-1.1-250k.calibration.json`；自定义 checkpoint/ONNX 默认不加载，可用 `calibration_path=` 显式指定。
- 结果新增字段：`calibration_applied`、`confidence_raw`、`uncertainty_score_raw`、`uncertainty_flag_raw`、`ood_score`、`ood_flag`、`uncertainty_threshold`（校准后为 `0.58`）。
- 校准只做后处理，不计入 `latency_ms`；校准文件缺失/格式错误时记录 `summary()["calibration"]["error"]`，推理继续使用未校准结果，不阻断主流程。
- 安全字段保持不变：`shadow_mode=true`、`authority="observe_only"`、`may_execute=false`、`requires_policy_review=true`；`predictor_suggested_actions()` 仍为空。
- 冒烟（ONNX 与 Torch 一致）：空白 8 帧 → `confidence=0.2`、`confidence_raw=0.916715`、`ood_score=12.6093`、`ood_flag=true`、`uncertainty_flag=true`；两种后端差异 `< 1e-6`（ood 距离 `< 1e-4`）。

## 6. 可复现命令

```bash
cd /Users/zzy/Desktop/code/thunder-agent

# 1) 拟合校准（输出文件必须不存在；已存在会拒绝覆盖）
.venv/bin/python training/predictor/calibrate_v1.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint models/fim-predictor-1.1/fim-predictor-1.1-250k.pt \
  --onnx models/fim-predictor-1.1/fim-predictor-1.1-250k.onnx \
  --out models/fim-predictor-1.1/fim-predictor-1.1-250k.calibration.json \
  --report-dir training/outputs/predictor/v1_fix3_calibration_250k

# 2) 校准后只读审计
.venv/bin/python training/predictor/fix_audit.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --checkpoint models/fim-predictor-1.1/fim-predictor-1.1-250k.pt \
  --onnx models/fim-predictor-1.1/fim-predictor-1.1-250k.onnx \
  --out-dir training/outputs/predictor/v1_fix3_calibrated_250k_audit \
  --calibration models/fim-predictor-1.1/fim-predictor-1.1-250k.calibration.json

# 3) 测试
.venv/bin/python -m pytest runtime/tests services/mobile/tests -q -o addopts="" --disable-warnings
# -> 54 passed
cd training && .venv/bin/python -m pytest tests -q -o addopts="" --disable-warnings
# -> 88 passed
```

## 7. 仍未解决 / 待用户确认

- 真实人工标注仍为 `0`；真实独立 Session 评测仍不足，不能宣称真实世界准确率。
- 时间头 MAE `0.258087` 仍略差于固定常数 `0.6` 的 `0.251136`（`beats_best_constant=false`），本轮未改模型权重。
- P1-1 `ShadowComparisonTracker.records` 无上限仍未修。
- OOD 只覆盖 7 维帧统计可检测的分布外输入，未知真实桌面分布仍可能漏检。
- **本阶段交付后停下等待确认**；未开始 1M 参数档、新架构方案 A、真实数据补采或 P1-1 修复。