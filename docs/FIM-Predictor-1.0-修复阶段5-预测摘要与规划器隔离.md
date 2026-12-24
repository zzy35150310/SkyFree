# FIM Predictor 1.0 修复阶段 5：预测摘要与规划器隔离（P1-3）

## 背景

最终审查问题 **P1-3**：`OnDemandVideoAdapter` 把 v1 未来预测文本拼进 `video.summary`，
`real_loop` 又将该摘要作为 `video_summary` / `video_timeline` 交给 lead 规划器和子智能体。
即使预测器没有执行权限，错误预测文本也可能诱导规划器误判界面变化。

本轮只处理 P1-3：**未来预测文本不再进入规划器可见上下文**，仍保留在独立 `future` /
`unified` 字段和影子日志中。未改模型权重、数据、标签、数据划分，也没有开启执行权限。

## 修改

- `runtime/fim_ondemand.py`
  - `OnDemandVideoAdapter.digest()` 不再把 `format_future_prediction(future)` 拼到 `summary`。
  - 无变化、有变化、预测失败三条路径的 `summary` 都只描述 **FIM v2 当前画面**。
  - 未来预测仍通过 `future` 与 `unified` 返回（含只读安全字段）。
- `runtime/fim_runtime_api.py`
  - 新增 `strip_future_prediction_from_summary()`：截断 `预测1s后：` / `未来预测不可用（`
    之后的预测文本，保留当前画面摘要。
  - 新增 `strip_future_prediction_from_context()`：递归清理规划器上下文（含历史视频摘要），
    返回副本，不修改原始观察/历史。
- `services/agent/real_loop.py`
  - `_ask_lead()` 的 `video_timeline` 与 `history`、`_subagent_context()` 的 `video_summary`
    在进入计划 payload 前统一过滤，作为旧适配器/历史残留的防线。
- `services/agent/subagents.py`
  - `SubAgentCoordinator._run()` 对直接传入的 `video_summary` 与裁剪后的 `history` 再过滤一次。

## 证据（synthetic 探针，仅验证隔离，不代表真实世界准确率）

审计脚本：`training/predictor/planner_isolation_audit.py`

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/planner_isolation_audit.py \
  --out training/outputs/predictor/v1_fix5_planner_isolation_audit/audit.json
```

输入是合成探针画面（灰底 320×240 → 中央白色矩形），使用真实
`training/checkpoints/fim.pt`（FIM v2）与真实
`models/fim-predictor-1.1/fim-predictor-1.1-250k.onnx`（FIM Predictor 1.1 250K，自动加载校准）
以及真实 `DeepSeekPlanner`（LLM 用假客户端捕获 prompt，不联网）。

输出文件：`training/outputs/predictor/v1_fix5_planner_isolation_audit/audit.json`

| 检查项 | 结果 |
|---|---|
| 适配器 `summary` 长度 | 101 字符，仅 FIM v2 当前画面描述 |
| 适配器 `summary` 是否含 `预测1s后` | 否 |
| 独立 `future` / `unified` 是否保留预测 | 是（`available=true`，`conf=0.20`，`unc=0.90`，`uncertainty_flag=true`） |
| 人为注入旧式预测文本后的 legacy summary | 含 `预测1s后`（用于验证防线） |
| lead prompt 长度 | 476 字符 |
| lead `video_timeline` | 与适配器当前摘要一致，不含 `预测1s后` |
| lead `history` 视频摘要 | `按需 FIM：画面无明显变化`（已剥离旧预测） |
| 子智能体 `video_summary` | 与适配器当前摘要一致，不含 `预测1s后` |
| 审计检查 | **10/10 通过**，`all_checks_passed=true` |
| 安全字段 | `shadow_mode=true`、`authority=observe_only`、`predictor_may_execute=false`、`requires_policy_review=true`、`bypass_allowed=false` |

说明：审计中 FIM v2 当前画面摘要仍显示 `change=disappear component=dialog ... conf=0.84`，
这是 **FIM v2 对当前变化的分类**，不是未来预测；P1-3 只隔离 FIM Predictor 的未来预测文本。

## 测试

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python -m pytest runtime/tests services/mobile/tests services/agent/tests -q -o addopts="" --disable-warnings
# 300 passed, 1 skipped, 15 warnings in 27.11s

cd training
.venv/bin/python -m pytest tests -q -o addopts="" --disable-warnings
# 89 passed, 67 warnings in 11.28s
```

新增/更新测试：

- `runtime/tests/test_fim_predictor_phase7.py`：适配器无变化/有变化/预测失败三条路径的
  summary 均不含未来预测；新增摘要/历史清理纯函数测试。
- `runtime/tests/test_fim_predictor_runtime.py`：旧原型适配器集成测试改为断言预测只在
  `future` / `unified`，当前摘要保留 FIM v2 的 `intent=click`。
- `services/agent/tests/test_subagents.py`：向观察与历史注入预测文本，确认 lead prompt、
  lead history、worker prompt 均无预测文本，且原始对象不被修改。
- `training/tests/test_planner_isolation_audit.py`：真实 250K 审计端到端检查与拒绝覆盖。

## 限制与待确认

- 本轮验证的是规划器隔离与只读安全边界；真实人工标注仍为 **0**，真实独立 Session 不足，
  不能据此声称真实世界预测准确率。
- P0-4 时间头不可靠、小时级真实 `general_runner` 长跑、1M 参数档/新架构等仍未处理。
- 请确认下一步优先项；确认前不进入下一阶段。