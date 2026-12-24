# FIM Predictor 1.0 · 修复阶段 1：时序数据与输入泄漏修复报告

> 范围：针对最终审查（`480a9a6`，结论 NO-GO）中的 **P0-1 AX 标签泄漏/训练推理分布错配** 和 **P0-2 静态历史帧/重复样本/背景共享**，先做数据生成与输入层修复，并在小规模数据上重新训练、只读审计。  
> **没有修改任何已有数据集、标签、数据划分、旧 checkpoint 或运行时默认行为；没有删除/覆盖现有文件。**

## 1. 本次推进内容

新增：
- `training/predictor/synth_temporal_v2.py`：真实时序合成数据生成器 v2。
  - 历史 8 帧：`t = -1.4, -1.2, ..., 0.0` 秒（5 FPS，最后一帧是“现在”）；
  - 未来帧：`t = +1.0` 秒；
  - 变化事件发生在 `t = time_to_change ∈ {0.2, 0.4, 0.6, 0.8, 1.0}`；
  - 历史帧有鼠标指针从起点逐步逼近目标控件的轨迹，事件时刻由轨迹进度决定（`time_to_change` 是可从历史推断的，不再是独立随机标签）；
  - 变化样本的未来帧在事件之后，idle 样本未来帧与当前帧一致；
  - **AX 输入固定全零**，每条记录与 manifest 明确写 `ui_state_policy=zeroed_match_runtime`、`ax_features_used=false`，与运行时 `observe(image)` 缺省全零输入一致；
  - Session 级划分，真实背景图按 train/val 隔离，未来帧 dHash 精确/近重复（Hamming≤4）重采样去重。
- `training/predictor/fix_audit.py`：只读审计脚本，检查时序运动、AX 全零、Session/背景隔离、dHash 重复、新模型合成指标、时间头、置信度探针、ONNX 一致性。
- `training/tests/test_predictor_temporal_v2.py`：4 项数据契约/隔离/审计测试。

未修改：
- 旧数据 `training/data/predictor_mix_en`、`predictor_mix_zh`、`predictor_real_phase3`；
- 旧 checkpoint `training/outputs/predictor/v1_phase5_en/*`；
- 运行时 `runtime/fim_predictor_v1.py`、`services/agent/*`（当前默认仍是旧 v1，仍为 Shadow Mode / NO-GO）。

## 2. 可复现命令

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training

# 生成小规模真实时序合成数据（1000 样本，约 4.6s）
.venv/bin/python predictor/synth_temporal_v2.py \
  --out data/predictor_temporal_v2_small \
  --n-train 800 --n-val 200 --seed 1201 \
  --real-ratio 0.45 --max-bg 80 --samples-per-session 6

# 30 轮 CPU 训练（约 97.7s，best epoch 27）
.venv/bin/python predictor/train_v1.py \
  --run-dir outputs/predictor/v1_fix_temporal_en_e30 \
  --train-dirs data/predictor_temporal_v2_small \
  --val-dirs data/predictor_temporal_v2_small \
  --epochs 30 --batch-size 64 --seed 42 --patience 6 --threads 2 \
  --onnx-iters 100 --latency-iters 100

# 修复审计
.venv/bin/python predictor/fix_audit.py \
  --data-dir data/predictor_temporal_v2_small \
  --checkpoint outputs/predictor/v1_fix_temporal_en_e30/fim_predictor_v1_best.pt \
  --onnx outputs/predictor/v1_fix_temporal_en_e30/fim_predictor_v1.onnx \
  --out-dir outputs/predictor/v1_fix_temporal_audit_v2

# 测试
.venv/bin/python -m pytest tests -p no:warnings
```

产物（均 ignored，不提交大文件）：
- 数据集：`training/data/predictor_temporal_v2_small/`（`manifest.json`、`labels.jsonl`、`images/`、`seq/`）
- 训练：`training/outputs/predictor/v1_fix_temporal_en_e30/`（`fim_predictor_v1_best.pt` 243,675 字节、`fim_predictor_v1.onnx` 238,391 字节、`metrics.json`、`train_log.jsonl`）
- 审计：`training/outputs/predictor/v1_fix_temporal_audit_v2/fix_audit.json`、`fix_audit.md`

## 3. 数据与泄漏审计结果

数据性质：**全部为 synthetic 合成数据**（`source=synthetic, label_source=synthetic`）；其中 399/1000 样本用真实桌面截图作为合成画布背景，但标签仍为合成生成，**不是真实人工标注数据**。

| 检查项 | train | val |
|---|---:|---:|
| 样本数 | 800 | 200 |
| Session 数 | 134 | 34 |
| 背景数 | 134 | 34 |
| 8 帧历史全相同比例 | 0.0 | 0.0 |
| 历史有运动比例 | 1.0 | 1.0 |
| 相邻帧平均绝对差（0–255） | 1.104863 | 1.095205 |
| 未来 `changed_ratio` 均值 | 0.247377 | 0.243491 |
| 非零 AX 样本数 | 0 | 0 |

- Session 重叠：`[]`；背景重叠：`[]`（`manifest.json` 与审计重算一致）。
- 未来帧 dHash 精确重复：within_train `0`、within_val `0`、cross_split `0`。
- 未来帧 dHash 近重复（Hamming≤4，基于保存后的 JPEG 重新计算）：within_train `7` 对、within_val `0` 对、val_with_any_train_match `0`。生成阶段在写入前已拒绝 58 次近重复尝试；train 内部剩余 7 对近重复属于同 Session/同背景相近场景的轻微近似，未跨 train/val。
- `ui_state_policy=zeroed_match_runtime`，`ax_features_used=false`。

## 4. 新模型合成验证集指标（synthetic-only，不是真实准确率）

参数：56,341；best epoch 27；best val_loss 3.641093；30 轮，CPU 2 threads，seed 42。

| 指标 | 新模型（时序 v2，全零 AX） | Persistence Baseline |
|---|---:|---:|
| `joint_acc` | **0.290** | 0.060 |
| `change_type_acc` | 0.450 | 0.120 |
| `change_type_macro_f1` | 0.457194 | 0.023810 |
| `component_acc` | 0.620 | 0.060 |
| `component_macro_f1` | 0.464537 | 0.012579 |
| `intent_acc` | 0.525 | 0.120 |
| `intent_macro_f1` | 0.493680 | 0.026786 |
| `state_mse` | 0.024296 | 0.068692 |
| `state_acc_tol_0.15` | 0.791250 | 0.746875 |
| `time_mae` | 0.279416 | 0.339000 |
| `ECE change_type` | 0.095969 | - |
| `ECE joint_confidence` | 0.209705 | - |
| `mean_confidence` | 0.492242 | - |
| `mean_uncertainty_score` | 0.486713 | - |
| `uncertainty_flag_rate` | 0.275 | - |
| `change_acc_unflagged / flagged` | 0.524138 / 0.254545 | - |

说明：新分数明显低于阶段五旧报告的 `0.968`，这是**移除 AX 标签泄漏、把静态分类改成真正时序任务后的诚实结果**；旧的 0.968 已被最终审查判定为无效（同一旧 checkpoint 在零 AX 下 `joint_acc` 只有 0.190）。新模型在合成验证集上略优于 Persistence（`joint_acc 0.290 vs 0.060`，`state_mse 0.024296 vs 0.068692`），但远未达到可部署水平。

ONNX / PyTorch 一致性（50 条 val 样本，全零 AX）：
- 最大绝对差：`future_state` 3e-07、`change_type_logits` 4.17e-06、`component_logits` 4.89e-06、`intent_logits` 3.34e-06、`time_to_change` 3e-07、`time_sigma` 1.2e-07、`confidence_logit` 1.01e-06；总体 `4.89e-06`。
- 推理延迟（CPU 单线程，训练 metrics）：ONNX median `1.2162ms` / P95 `1.7705ms`；Torch median `1.073ms` / P95 `1.4885ms`。

## 5. 仍未修复的 P0（本次如实保留）

### 5.1 时间头仍无效（P0-4 未修复）

176 条 changed val 样本：
- `time_to_change` 目标均值 `0.614773`、std `0.294665`；
- 模型预测均值 `0.615347`、std `0.095431`（几乎塌缩到常数）；
- 模型 `MAE = 0.275258`，**差于固定常数 0.6 的 `0.251136`**；
- `beats_best_constant=false`。

### 5.2 置信度/不确定性在 OOD/真实弱标注上仍失真（P0-3 未修复）

| 探针（全零 AX） | 新模型预测 | time | confidence | uncertainty | flag |
|---|---|---:|---:|---:|---|
| 纯灰空白 `blank_gray` | `disappear/dialog/dismiss` | 0.598661 | 0.942053 | 0.146804 | false |
| 随机噪声 `random_noise` | `selection/menu/click` | 0.577231 | 0.415693 | 0.507518 | false |
| 合成 val 重复帧 `val_static_repeat` | `selection/link/click` | 0.731723 | 0.370464 | 0.591023 | true |
| 合成 val 运动样本 `val_real_motion_sample` | `selection/link/click` | 0.724435 | 0.369116 | 0.591573 | true |
| 真实 phase3 弱标注样本 `real_phase3_sample` | `disappear/dialog/dismiss` | 0.591506 | 0.937141 | 0.152680 | false |

旧 checkpoint 对照：`blank_gray` conf `0.972406`、`real_phase3_sample` conf `0.959471`，均 flag=false。新模型对空白/真实弱标注仍高置信度误报（0.94/0.94），只是比旧模型略低；**不能宣称置信度已校准**。正面信号：合成 val 上 `change_acc_unflagged 0.524138` 高于 `flagged 0.254545`，`flag_rate 0.275`，说明不确定性对合成样本有一定区分度，但对 OOD 仍失败。

### 5.3 其他未解决项

- **P1-1 影子记录内存无上限**：`runtime/fim_predictor_v1.py` 本次未改，仍存在。
- **阶段六真实数据**：真实人工标注仍为 0，真实弱标注仅 1 条，8 类真实场景未采集，真实世界准确率未验证。
- **运行时切换**：新 checkpoint 只在修复审计目录中，未替换运行时默认 checkpoint；当前线上/默认仍是旧的 Shadow Mode v1，结论仍为 **NO-GO**。

## 6. 结论与待确认事项

**本次完成的是“数据与输入泄漏修复”这一小步**：时序历史不再 100% 静态、AX 泄漏移除、train/val Session 与背景隔离、未来帧无跨 split 重复、小规模重训与只读审计跑通；测试 `73 passed in 11.20s`。

**整体结论仍是 NO-GO**：时间头、OOD 置信度/不确定性仍失败，真实数据不足，P1 影子内存未修。下一步若继续，应优先做：
1. 时间头专门修复（或明确降级为不确定输出，不参与规划）；
2. 置信度校准/不确定性训练（引入 OOD 负样本 + 校准集，避免空白/真实桌面高置信误报）；
3. 修复影子记录内存无上限（`ShadowComparisonTracker` 环形缓冲/截断）。

请确认是否按上述顺序进入下一小步；确认前不修改现有运行时默认行为、不替换旧 checkpoint。