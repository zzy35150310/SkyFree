# FIM Predictor 1.0 · 修复阶段 2：时间头运动特征修复

日期：2026-12-24  
范围：只处理最终审查遗留的 **P0-4 时间头无效** 这一小步；不改数据集、标签、数据划分、旧 checkpoint、运行时默认行为。

> 数据声明：本文所有指标均来自 `training/data/predictor_temporal_v2_small` 的 **synthetic 合成数据**，不是真实世界准确率；真实人工标注仍为 0。

## 1. 问题与假设

修复阶段 1 的新模型（56,341 参数）在 176 条 changed synthetic val 上：
- `time_to_change` 预测均值 `0.615347`、std `0.095431`，目标均值 `0.614773`、std `0.294665`；
- `MAE=0.275258`，差于固定常数 0.6 的 `0.251136`，`beats_best_constant=false`。

诊断：阶段 1 模型把每帧经 CNN 全局平均池化成 48 维，合成画面中约 5px 的指针位移会被全局平均稀释，融合向量难以恢复“指针走了多远、离目标还有多远”，因此时间头塌缩到接近常数。

先做了一个快速特征探针（只用于验证假设，不是模型成绩）：从 8 帧历史直接计算帧差质心、速度、当前估计位置和相对画面中心的径向运动共 46 维，仅用 16 维小 MLP 在 800 条 train 上拟合时间；176 条 changed val 上 `MAE=0.0282`，说明这些低层运动特征确实包含时间信号。

## 2. 实现

修改文件：
- `training/predictor/model_v1.py`
  - 新增 `ARCH_STRUCTURED_MOTION = "fim_predictor_1.0_structured_gru_motion"` 与 `MotionStructuredFIMPredictor`；
  - 从输入历史直接计算 46 维运动特征（7 帧差的质心 x/y、log 质量、6 步位移 dx/dy/speed、当前估计位置、半径、径向速度、平均速度、速度标准差、速度趋势）；
  - 16 维运动嵌入进入融合层，同时**时间头和时间 sigma 头直接接收 `[80 维融合向量, 16 维运动嵌入]`（96→1）**，避免细粒度时间信号在 80 维融合向量里被稀释；
  - 不改变外部输入契约（仍是 `history/dt/ui_state`），旧 `StructuredFIMPredictor` 与旧 checkpoint 加载路径保持兼容。
- `training/predictor/train_v1.py`
  - 新增 `--variant structured|motion`，`config.variant` 写入 metrics；默认仍为 `structured`。

模型规模：`58,405` 参数（旧模型 `56,341`，增加 2,064 参数）；ONNX `292,509` 字节（旧 `238,391`）。

中间实验说明：先训练了一版把运动嵌入只并入融合层的 `v1_fix2_motion_e40`，changed val `MAE=0.247474`（仅比常数 0.251136 好一点）、预测 std 仍只有 `0.107576`，判定不够；随后改为时间头直接接收运动嵌入，训练最终版本 `v1_fix2_motion_v2_e50`。中间产物保留在 ignored 目录，不采用、不替换任何默认 checkpoint。

## 3. 可复现命令

数据沿用修复阶段 1 已生成的 `training/data/predictor_temporal_v2_small`（未重新生成、未改标签或划分）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py \
  --variant motion \
  --run-dir outputs/predictor/v1_fix2_motion_v2_e50 \
  --train-dirs data/predictor_temporal_v2_small \
  --val-dirs data/predictor_temporal_v2_small \
  --epochs 50 --batch-size 64 --seed 42 --patience 10 --threads 2 \
  --onnx-iters 100 --latency-iters 100
```

只读审计（新输出目录，避免覆盖旧审计）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/fix_audit.py \
  --data-dir data/predictor_temporal_v2_small \
  --checkpoint outputs/predictor/v1_fix2_motion_v2_e50/fim_predictor_v1_best.pt \
  --onnx outputs/predictor/v1_fix2_motion_v2_e50/fim_predictor_v1.onnx \
  --out-dir outputs/predictor/v1_fix2_motion_v2_audit
```

测试：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python -m pytest tests -q -o addopts="" --disable-warnings
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python -m pytest runtime/tests/test_fim_predictor_phase7.py -q -o addopts="" --disable-warnings
```

## 4. 结果（全部 synthetic）

训练：best epoch `35`，共跑 `46` 轮后 early stop，`best_val_loss=3.10761`，依赖/种子与阶段 1 一致，CPU 训练。

### 4.1 主指标对比

| 指标 | 阶段 1 模型 | 阶段 2 运动模型 | Persistence |
|---|---:|---:|---:|
| 参数量 | 56,341 | 58,405 | - |
| val joint_acc | 0.290 | **0.410** | 0.060 |
| change_type_acc / Macro-F1 | 0.450 / 0.457194 | **0.535 / 0.575061** | 0.120 / 0.023810 |
| component_acc / Macro-F1 | 0.620 / 0.464537 | **0.725 / 0.625829** | 0.060 / 0.012579 |
| intent_acc / Macro-F1 | 0.525 / 0.493680 | **0.615 / 0.626067** | 0.120 / 0.026786 |
| state_mse | 0.024296 | 0.024022 | 0.068692 |
| time_mae（全部 200 条） | 0.279416 | **0.184711** | 0.339000 |
| time_rmse | 0.321842 | **0.227041** | 0.454973 |
| ECE change_type | 0.095969 | 0.101460 | - |
| ECE joint_confidence | 0.209705 | 0.251454 | - |
| mean_confidence | 0.492242 | 0.655964 | - |
| uncertainty_flag_rate | 0.275 | 0.050 | - |
| change_acc_unflagged / flagged | 0.524138 / 0.254545 | 0.547368 / 0.300000 | - |

### 4.2 P0-4 时间头专项（176 条 changed val）

| 指标 | 阶段 1 | 阶段 2 |
|---|---:|---:|
| target_mean / std | 0.614773 / 0.294665 | 0.614773 / 0.294665 |
| pred_mean / std | 0.615347 / 0.095431 | 0.626305 / 0.167633 |
| MAE | 0.275258 | **0.163053** |
| 固定常数 0.6 MAE（最优常数） | 0.251136 | 0.251136 |
| beats_best_constant | false | **true** |

阶段 2 的 changed val MAE 比固定常数 0.6 低约 35.1%，预测 std 从 0.095 提升到 0.168；在 synthetic 上时间头不再是常数预测。**注意：这仍只是合成指针轨迹上的证据，真实桌面尚未验证。**

### 4.3 ONNX 一致性、延迟与资源

- 50 条 val 样本 ONNX/PyTorch 最大绝对差：`8.11e-06`（`future_state` 3.6e-07、`change_type_logits` 8.11e-06、`component_logits` 6.79e-06、`intent_logits` 6.91e-06、`time_to_change` 6e-07、`time_sigma` 2.1e-07、`confidence_logit` 1.52e-06）。
- 训练 metrics 中：Torch CPU 单线程 median `1.158ms` / P95 `1.5615ms`；ONNX median `1.0211ms` / P95 `1.4064ms`。
- ONNX 文件 `292,509` 字节；未同时运行多个训练任务；训练帧仍为 `seq/*.npy`（8×64×64 灰度）与 `images/*.jpg`。

## 5. 仍未解决的问题（整体仍 NO-GO）

修复阶段 2 只解决了“时间头在合成验证集上不优于常数”的问题，以下问题仍存在：

1. **P0-3 置信度/OOD 仍未修复，且本次 ECE 变差**：mean_confidence `0.655964`，joint_acc `0.410`，`ECE joint_confidence=0.251454`（阶段 1 为 `0.209705`）；`uncertainty_flag_rate` 只有 `0.05`，漏报风险更高。
2. **探针仍高置信误报**：
   - `blank_gray` → `disappear/dialog/dismiss`，`time=0.657535`，`confidence=0.971273`，`flag=false`；
   - 真实 phase3 弱标注样本 → `disappear/dialog/dismiss`，`time=0.807796`，`confidence=0.970472`，`flag=false`；
   - `val_static_repeat` 预测 `none/unknown/click`，三分类不一致；`random_noise` 虽 `flag=true`，但 `confidence=0.480926`。
3. **真实数据仍不足**：真实人工标注 0 条，真实弱标注仅 1 条 `phase3-real-01-000010`；8 类真实场景未采集，真实世界准确率未验证。
4. **P1-1 影子记录内存无上限**：`runtime/fim_predictor_v1.py` 仍未改。
5. **新 checkpoint 未接入运行时**：`v1_fix2_motion_v2_e50` 仅存在 ignored 输出与审计目录；运行时默认仍是旧的 `v1_phase5_en`，`ARCH_V1` 白名单也未放开新架构；不修改默认行为。

## 6. 测试

- 新增 `training/tests/test_predictor_motion_v2.py`（5 项）：模型形状/参数量/直接时间头维度、静态与移动指针运动特征、checkpoint 往返与旧模型兼容、ONNX 导出与一致性、`--variant motion` CLI。
- 训练侧完整测试：`78 passed, 67 warnings in 12.46s`。
- 运行时 Predictor 回归：`9 passed, 8 warnings in 2.33s`。

## 7. 结论与下一步

**本轮完成“时间头运动特征修复”这一小步**：在 synthetic val 上时间头首次优于固定常数（MAE `0.163053` vs `0.251136`），分类指标同步提升；但 ECE 变差、空白/真实弱标注仍高置信误报，真实人工标注为 0，影子记录内存仍未限制，因此整体结论仍是 **NO-GO**。

下一步若继续，按风险优先应做：
1. 置信度/不确定性校准（OOD 负样本 + 独立校准集，重点修空白/真实弱标注高置信误报与 ECE 变差）；
2. 修复 `ShadowComparisonTracker` 影子记录内存无上限（环形缓冲/硬上限）；
3. 真实数据采集与人工标注（当前本机截屏受限，需独立 Session 或人工补录样本）。

确认前不修改现有运行时默认行为、不替换旧 checkpoint。