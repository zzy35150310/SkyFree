# FIM Predictor 1.0 · 阶段六交付报告：真实世界测试

日期：2026-12-24
状态：阶段六评测系统、报告生成与测试已完成；**真实数据采集未完成**——本轮尝试通过 daemon 录制受控真实窗口 Session 时遇到 `capture_failed: No shareable display is available`（屏幕当前不可共享/可能已锁屏），未采到新帧。因此真实 benchmark 只跑在阶段三已有的 1 条真实弱标注样本上，`status=insufficient_real_samples`，**以下真实指标仅用于验证评测流程，不构成可信真实世界准确率结论**；仍缺 Finder/Safari/VS Code/系统设置/滚动/加载/弹窗/遮挡/未知组件等场景，也缺人工标签。

## 1. 本阶段实现

| 任务书要求 | 实现 / 证据 |
|---|---|
| 独立真实测试数据来自独立录制 Session | 评测脚本只接受 `source=real_desktop`（默认排除 synthetic），按 `session_id` 记录并统计；本轮新录制因屏幕不可共享失败，使用阶段三独立真实 Session `phase3-real-01`（1 条 weak_label）冒烟 |
| 真实人工标签与自动标签分开统计 | `by_label_source` 分组：`human` 与 `weak_label` 分开；本轮 `human=0`，`weak_label=1`，报告明确无人工标签 |
| 不同应用表现 | `by_app` 分组（本轮仅 `SkyFree` 1 条，`status=insufficient_samples`）；缺失应用在报告风险中列明 |
| 不同类别误报率 | `false_positive_by_change_type/component/intent`：每类 `TP/FP/FN/TN`、`FPR=FP/(FP+TN)`、`FDR=FP/(TP+FP)`、support、predicted_count |
| 推理延迟 | 真实样本 batch=1、CPU 单线程 100 次：PyTorch median `0.8005ms` / P95 `1.0304ms`；ONNX median `0.6584ms` / P95 `0.7617ms` |
| 持续运行资源占用 | ONNX 仅推理循环 12.009s、15,781 次（1314.1 inf/s），进程 CPU `95.27%`，RSS start `243.719MB` → end `73.203MB` / peak `243.719MB`（macOS 回收空闲页，短时测试不能判定泄漏；需更长时复测） |
| 预测提前量 | `lead_time_metrics`：正变化样本 `n_positive_change=0`，无变化样本 `n_no_change=1`，误报率 `1.0`，预测时间 `0.69063s`；正变化提前量字段已实现待真实变化样本 |
| 与 Persistence Baseline 对比 | 同数据同指标表：状态 MSE `0.242410` vs `0.000005`；change Acc `0.0` vs `1.0`；joint Acc `0.0` vs `1.0`；time MAE `0.3094` vs `0.0`（n=1，仅流程验证） |
| 输出 benchmark.json / benchmark.md / 错误样本报告 / 混淆矩阵 / 性能报告 | 全部生成在 `training/outputs/predictor/v1_phase6_real_eval_v2/`：`benchmark.json`、`benchmark.md`、`confusion_matrix.json`、`error_samples.json`、`error_report.md`、`performance.json`、`performance_report.md` |

新增代码/工具：
- `training/predictor/benchmark_v1.py`：独立真实评测系统（分类指标、按标签来源/应用分组、每类误报率、混淆矩阵、提前量、延迟、12s 资源采样、错误样本、报告）。
- `training/predictor/eval_harness_app.py`：受控 Tkinter/Aqua 测试窗口（真实屏幕像素，非原生 Finder/Safari；用于将来屏幕可共享时录独立 Session）。
- 新增测试 `training/tests/test_predictor_phase6.py`（4 项）：误报率/混淆矩阵数学、提前量、端到端评测产物与不覆盖、默认排除 synthetic。

## 2. 本轮真实评测结果（n=1，弱标签，仅流程验证）

数据：`training/data/predictor_real_phase3`（阶段三 `phase3-real-01`，1 条 `source=real_desktop`, `label_source=weak_label`，app=`SkyFree`）。
模型：`fim_predictor_v1_best.pt`（阶段五 `predictor_mix_en` synthetic-only 训练，56,341 参数）。

- 唯一真实样本：真实弱标签 `none / unknown / idle / t=1.0s`；模型预测 `disappear / dialog / dismiss / t=0.69063s`，confidence `0.959471`，uncertainty_score `0.12844`，uncertainty_flag `false`，state_mse `0.242410`。
- 关键负面观察：**synthetic-only 模型在真实静态桌面上出现高置信度误报（预测 disappear/dialog/dismiss），ECE change `0.9439`、joint `0.9595`，置信度显著未校准**。这与阶段五 synthetic 高指标形成明显反差，说明不能将 synthetic 成绩当真实准确率；阶段七接入只能 Shadow Mode 且不得越过安全审核。
- 混淆矩阵（1 条）：`true none -> pred disappear`，完整 9×9/9×9/8×8 见 `confusion_matrix.json`。
- 误报率：`disappear` FPR `1.0`、FDR `1.0`；其他类无预测正例（FPR 0，FDR `—`）；其余误报率统计逻辑在单元测试中用受控数据验证。

## 3. 采集失败与场景缺口（如实记录）

尝试命令（受控窗口 + 真实屏幕录制）：

```bash
.venv/bin/python training/predictor/eval_harness_app.py --duration 18 &
.venv/bin/python training/predictor/session_recorder.py \
  --out-root training/data/predictor_raw_phase6 --session-id phase6-harness-01 \
  --app SkyFreeEvalHarness --fps 5 --duration 17 \
  --daemon-bin native/.build/release/thunder-agentd \
  --event-interval 0.5 --privacy-exclude-rect 0,0,1408,40 ...
# 实际结果：capture failed: capture_failed: No shareable display is available
```

- 失败目录 `training/data/predictor_raw_phase6/phase6-harness-01/` 仅留下 `events.jsonl` 的 `capture_started` 记录与空 `frames/`，没有伪造帧；受控窗口进程已关闭。
- 直接调用 daemon `capture` 同样返回 `No shareable display is available`（当前显示器不可共享/可能锁屏），所以本轮无法新录任何真实桌面 Session。
- 场景覆盖：仅阶段三 `SkyFree` 1 条静态弱标注样本；**Finder 文件操作、Safari 页面切换、VS Code 编辑、系统设置、窗口开关、页面滚动、加载动画、弹窗、窗口遮挡、未知组件均未采集**；人工标签 0 条。阶段六要形成可信 benchmark 需屏幕可共享后录制 ≥20 条（建议 6 个应用 × 多 Session）并做独立人工标注。

## 4. 可复现命令与产物

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python -m pytest tests/test_predictor_phase6.py -p no:warnings
# 4 passed in 2.48s
.venv/bin/python -m pytest -p no:warnings
# 63 passed in 11.06s

.venv/bin/python predictor/benchmark_v1.py \
  --data-dirs data/predictor_real_phase3 \
  --out-dir outputs/predictor/v1_phase6_real_eval_v2 \
  --checkpoint outputs/predictor/v1_phase5_en/fim_predictor_v1_best.pt \
  --onnx outputs/predictor/v1_phase5_en/fim_predictor_v1.onnx \
  --latency-iters 100 --resource-seconds 12
```

产物（全部在 `.gitignore` 的 `training/outputs/` 下，未提交）：
- `training/outputs/predictor/v1_phase6_real_eval_v2/benchmark.json`
- `.../benchmark.md`
- `.../confusion_matrix.json`
- `.../error_samples.json`、`.../error_report.md`
- `.../performance.json`、`.../performance_report.md`
- 过程产物（ignored）：`training/outputs/predictor/v1_phase6_real_eval/`（3s 资源冒烟首版）、`training/data/predictor_raw_phase6/phase6-harness-01/`（采集失败审计）

## 5. 待确认 / 下一步

- 当前屏幕不可共享导致无法完成阶段六的真实转录制；需等显示器解锁/可共享，或由用户手动授予/开启屏幕录制后重新运行 `eval_harness_app.py` + `session_recorder.py`（保留 `--privacy-exclude-rect` 边界打码），再 `build_dataset.py` + `benchmark_v1.py`。
- 需要人工标签（`label_source=human`）样本才能满足任务书“真实人工标签和自动生成标签分开统计”；在拿到之前，阶段六只能给出 `insufficient_real_samples` 状态与流程验证结果，不能宣称真实世界准确率。
- 阶段七（接入 SkyFree）尚未开始；阶段五 synthetic 模型在真实样本上的高置信度误报说明阶段六真实数据/校准是进入阶段七前必须补的短板。