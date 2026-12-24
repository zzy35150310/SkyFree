# FIM Predictor 1.0 · 阶段七：接入 SkyFree（影子模式）报告

日期：2026-12-24
范围：只推进阶段七“接入 SkyFree”，未进入最终审查，未修改任何训练数据、标签或数据划分。

## 1. 本阶段交付内容

| 文件 | 作用 |
|---|---|
| `runtime/fim_predictor_v1.py` | **v1 运行时**（`V1PredictorRuntime`）：懒加载阶段五 `fim_predictor_1.0_structured_gru`，支持 ONNX Runtime 与 PyTorch 双后端；输出 8 维结构化未来状态、change/component/intent、time_to_change、confidence、uncertainty；支持关闭、加载失败降级、ONNX 推理异常自动回退 PyTorch；所有输出强制带 `shadow_mode=True`、`authority="observe_only"`、`may_execute=False`、`requires_policy_review=True` |
| `runtime/fim_predictor_v1.py` 内 `ShadowComparisonTracker` | **记录预测与真实结果差异**：每帧预测入队，1 秒后的真实帧用 `training/predictor/build_dataset.py::auto_diff_labels` 生成 weak_label、`structured_state.py::structured_state_target` 生成 8 维实际状态；对比 event_match / 变化检测 / FP / FN / state MSE / time 误差，并**追加**写入 JSONL（不覆盖）。明确标注 `actual_label_source="weak_label_auto_diff"`，不是人工标签 |
| `runtime/fim_runtime_api.py` | **统一接口**（`FIMRuntime`、`build_unified_payload`，schema `skyfree.fim.unified.v1`）：FIM v2 当前感知 + Predictor v1 未来预测独立运行、合并输出；`sanitize_future_for_prompt` 递归剥离任何 `actions/execute/click/key/...` 键；`predictor_may_execute()` 固定 False、`predictor_suggested_actions()` 固定空列表；`format_future_prediction` 兼容 v1 与旧原型摘要 |
| `runtime/fim_ondemand.py`（增量修改） | `OnDemandVideoAdapter.digest()` 保留原有 FIM v2 流程，额外对 future 结果做安全清洗，并在返回中附带 `unified` 统一 payload；Predictor 出错只写 `future.error`，不影响 FIM v2 结果 |
| `services/agent/general_runner.py`（增量修改） | 默认 Predictor 从旧 proto 切换为 v1 `V1PredictorRuntime`；新增 `--predictor-backend {auto,onnx,torch,off}`、`--predictor-onnx`、`--predictor-shadow-log`；默认影子日志 `logs/general/predictor_shadow/<run>.jsonl`；保留 `--no-predictor`；`--help` 可查 |
| `services/agent/mcp_server.py`（增量修改） | `fim_predict` 工具切换到 v1 运行时，新增 `onnx`、`backend` 参数；返回 payload 增加 `shadow_mode/may_execute/requires_policy_review/safety`；`backend="off"` 时不截屏直接返回 disabled |
| `runtime/predictor_phase7_smoke.py` | 可复现接入冒烟脚本：正式 v1 checkpoint + ONNX，验证 Torch/ONNX 一致性、延迟、影子对比、统一接口、关闭 Predictor |
| `runtime/tests/test_fim_predictor_phase7.py` | 阶段七 9 项单元/集成测试（不依赖 ignored 正式权重，在 tmp 随机初始化小模型并导出 ONNX） |

未改动：FIM v2 模型与训练流程、任何训练数据/标签/划分、阶段三~六产物；旧 `runtime/fim_predictor_runtime.py` 保留兼容，未删除。

## 2. 任务书阶段七核对

| 要求 | 状态 | 证据 |
|---|---|---|
| 1. 保留原有 FIM v2 | 已完成 | `training/checkpoints/fim.pt` 原样；`OnDemandFIM` 未改模型/训练；冒烟 `fim_v2_model_loaded=true`、`fim_v2_changed=true` |
| 2. 两个模型独立运行 | 已完成 | `FIMRuntime` 分别调用 `OnDemandFIM.analyze` 与 `V1PredictorRuntime.observe`，异常隔离（测试 `test_unified_interface_failure_does_not_break_fim_v2`） |
| 3. FIM v2 当前界面状态感知 | 已完成 | 仍由 `OnDemandFIM` 只在有变化时分析 128×128 小片，输出 `fim` 字段；`unified.current.model="fim_v2"` |
| 4. Predictor 负责未来预测 | 已完成 | `unified.future.model="fim_predictor_1.0"`；v1 输出 8 维 future_state + 事件/时间/置信度/不确定性 |
| 5. 统一接口传递预测结果 | 已完成 | `runtime/fim_runtime_api.py`：`schema="skyfree.fim.unified.v1"`，`mode="shadow"`，含 `current` / `future` / `safety`；`OnDemandVideoAdapter` 返回 `unified` |
| 6. 记录预测与真实结果差异 | 已完成（weak_label 诊断） | `ShadowComparisonTracker`；冒烟写入 `training/outputs/predictor/v1_phase7_runtime_eval/shadow_comparison.jsonl`；测试验证追加不覆盖 |
| 7. 支持关闭 Predictor | 已完成 | `V1PredictorRuntime(backend="off")` / `enabled=False` 返回 None；CLI `--no-predictor`、`--predictor-backend off`；MCP `backend="off"` 返回 disabled 且不截屏；关闭时 FIM v2 仍工作 |
| 8. 加载失败回退 | 已完成 | `auto`：ONNX 缺失/损坏 → PyTorch；显式 `onnx` 失败 → 返回 error dict；两后端都失败 → error dict，不抛异常；测试 `test_v1_disabled_and_load_failure_fallback` |
| 9. 支持 ONNX Runtime 推理 | 已完成 | `runtime/fim_predictor_v1.py` 使用 `onnxruntime.InferenceSession(CPUExecutionProvider)`；主 `.venv` 已安装 `onnxruntime 1.32.0`（`uv pip install --python .venv/bin/python onnxruntime`）；一致性见下 |
| 10. 预测不绕过安全审核 | 已完成（结构约束+测试） | 预测输出无执行权限字段；`sanitize_future_for_prompt` 剥离动作键；`predictor_may_execute()` 固定 False；`predictor_suggested_actions()` 恒空；`PolicyEngine` 仍拒绝 `shell.run`/`file.delete`（测试 `test_predictions_cannot_bypass_policy_engine`）；`RealLoop` 的 policy preflight 未改动 |
| Shadow Mode | 已完成 | 所有运行时结果带 `shadow_mode=true`、`authority="observe_only"`；只观察/预测，不控制鼠标键盘，不新增执行路径 |

## 3. 可复现证据（命令、路径、数字）

### 3.1 单元/集成测试

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python -m pytest runtime/tests/test_fim_predictor_phase7.py -q -p no:warnings
# 9 passed

.venv/bin/python -m pytest runtime/tests services/agent/tests -p no:warnings
# 283 passed, 1 skipped in 31.19s

cd training && .venv/bin/python -m pytest tests -p no:warnings
# 63 passed in 7.31s
```

阶段七测试覆盖：
- `test_v1_onnx_matches_torch_and_reports_shadow_flags`：ONNX / PyTorch 输出与影子安全字段；
- `test_v1_disabled_and_load_failure_fallback`：关闭、ONNX 缺失/损坏回退、双缺失降级；
- `test_unified_interface_failure_does_not_break_fim_v2`：Predictor 失败不影响 FIM v2；
- `test_shadow_tracker_records_weak_label_comparison_and_appends_log`：影子对比 JSONL 追加不覆盖 + weak_label 声明；
- `test_unified_interface_sanitizes_action_keys_and_marks_readonly`：动作键剥离、只读标记、异常隔离；
- `test_adapter_emits_unified_payload_and_future_flags`：按需适配器统一 payload 与错误降级；
- `test_predictions_cannot_bypass_policy_engine`：安控策略拒绝高风险动作；
- `test_general_runner_cli_defaults_to_v1_predictor`：CLI 默认 v1 与参数；
- `test_mcp_fim_predict_v1_payload_and_off_switch`：MCP 工具 v1 payload/off 开关。

### 3.2 正式 v1 产物接入冒烟（合成测试帧，非真实准确率）

命令：
```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python runtime/predictor_phase7_smoke.py \
  --out-dir training/outputs/predictor/v1_phase7_runtime_eval
```

产物（ignored）：
- `training/outputs/predictor/v1_phase7_runtime_eval/report.json`
- `training/outputs/predictor/v1_phase7_runtime_eval/shadow_comparison.jsonl`

数字（输入为脚本内确定性生成的 640×400 合成测试帧，**不是真实桌面数据**）：
- 正式权重：`training/outputs/predictor/v1_phase5_en/fim_predictor_v1_best.pt`、`fim_predictor_v1.onnx`
- Torch：`observe` 端到端（含预处理+推理+影子队列）median `0.9977ms` / P95 `1.6086ms`，最后一次纯推理 `0.63ms`
- ONNX：`observe` 端到端 median `1.0525ms` / P95 `1.4558ms`，最后一次纯推理 `0.701ms`
- Torch vs ONNX：`future_state` 最大绝对差 `0.0`、`time_abs_diff 0.0`、`confidence_abs_diff 0.0`、`uncertainty_abs_diff 0.0`，`change_type` 一致、`uncertainty_flag` 一致
- 统一接口：`fim_v2_model_loaded=true`、`fim_v2_changed=true`，FIM v2 预测 `none/unknown/idle conf=0.762542`；Predictor ONNX 可用，输出 `disappear/dialog/dismiss conf≈0.91`（合成帧上的输出，不能当真实准确率）
- 关闭 Predictor：`future.enabled=false`、`future.result=null`，FIM v2 仍 `model_loaded=true`、`changed=true` 且输出预测
- 影子对比（合成测试帧，`actual_label_source=weak_label_auto_diff`）：`n_predicted=4`、`n_compared=3`、`weak_label_event_match_rate=0.0`、`change_detection_accuracy=0.666667`、`false_positive_rate=0.333333`、`false_negative_rate=0.0`、`mean_state_mse=0.151663`、`mean_time_abs_error=0.5433`、`mean_confidence=0.920002`、`mean_uncertainty_score=0.188517`、`uncertainty_flag_rate=0.0`、`log_errors=0`
  - 注意：这组数字只说明影子对比链路能跑通，且再次暴露模型在静态/简单帧上“高置信度但事件不匹配”的现象，**不是真实世界准确率**。

### 3.3 MCP `fim_predict` 工具端到端（真实 v1 ONNX，假 daemon 提供静态 PNG）

在临时 `fake-daemon`（`capture` 返回一张 640×400 静态 PNG）下通过 `MCPServer.handle("tools/call", fim_predict, {frames:8, backend:"onnx"})` 调用：
- `isError=false`、`frames_captured=8`、`backend="onnx"`、`arch="fim_predictor_1.0_structured_gru"`、`model_loaded=true`
- `latency_ms=0.683`
- `change_type="disappear"`、`component="dialog"`、`intent="dismiss"`、`confidence=0.970526`、`uncertainty_flag=false`
- `shadow_mode=true`、`may_execute=false`、`requires_policy_review=true`、`safety.bypass_allowed=false`
- 说明：该测试只验证 MCP 工具与真实 v1 运行时接线；输入是假 daemon 返回的静态 PNG，不是真实屏幕录制，也没有真实标签，不代表准确率。

## 4. 失败/限制与如实声明

1. **模型来源与真实能力**：v1 checkpoint 仍只在 `predictor_mix_en` **synthetic** 数据上训练（阶段五）；阶段六仅 1 条真实弱标注样本且出现高置信度误报（confidence 0.959、ECE 0.944）。本次接入没有重新训练、没有新增真实数据，不能宣称真实世界准确率。
2. **影子对比的真实标签**：自动对比使用 `auto_diff_labels` 生成的 weak_label，不是人工标签；报告中所有 `weak_label_*` 指标只是接入诊断，不能当 benchmark 准确率。
3. **真实桌面运行**：本轮未重新尝试真实桌面录制（阶段六环境 `capture_failed: No shareable display is available` 的限制未见解除）；因此没有“真实 macOS 桌面长时间影子运行”的成绩。
4. **旧 proto 运行时**：`runtime/fim_predictor_runtime.py` 保留用于兼容/旧测试；`general_runner` 与 MCP 默认已切到 v1。`services/mobile/server.py` 的 health 字段仍指向旧 proto/旧 metrics，本阶段未改（不影响主 SkyFree 接入，后续可单独迁移）。
5. **依赖变更**：主 `.venv` 新增 `onnxruntime 1.32.0`（及其依赖 flatbuffers/protobuf）与 `onnx 1.24.0`（用于测试导出小型 ONNX）；未改动 `training/.venv`。

## 5. 下一阶段

阶段七交付完成；下一阶段为**最终审查**（数据泄漏/重复、分类冒充预测、过度依赖 synthetic、置信度虚高、ONNX/Torch 一致性、内存泄漏/长时间性能、错误预测对 Agent 的影响）。按此前约定，下一次触发继续推进最终审查。