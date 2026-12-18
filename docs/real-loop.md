# 真实端到端闭环（看 → 想 → 点 → 验收）

`services/agent/real_loop.py` 把真实 macOS 桌面操作串成闭环：截屏 + AX 摘要观察、规划器出动作、策略检查后经 `thunder-agentd` 执行、再用 AX 状态验收。它不依赖动作返回的 `ok` 来判断成功。

## 闭环流程

```mermaid
flowchart LR
    A[run_started] --> B[observe<br/>MacOSScreenBackend.capture<br/>+ ax_snapshot 摘要]
    B --> C[plan<br/>ScriptedPlanner / DeepSeekPlanner]
    C --> D{策略检查<br/>PolicyEngine}
    D -- 非 AUTO --> X[policy_denied<br/>拒绝执行]
    D -- AUTO --> E[action<br/>MacOSActionBackend.execute<br/>带 epoch 取消]
    E --> F[observe post<br/>新截图 + 新 AX 摘要]
    F --> G[verify<br/>AXVerifier 读 AX 文本/状态]
    G -- 通过 --> H[run_done: done / PASS]
    G -- 未通过且未超预算 --> B
    G -- 预算/步数超限 --> I[run_done: budget_exceeded]
```

每个事件写入 JSONL：`run_started`、`observe`（pre/post，含截图路径与 AX 摘要）、`plan`、`action`（动作、结果、耗时）、`verify`（PASS/原因）、`budget_updated`、`run_done`；异常时有 `run_cancelled` / `budget_exceeded` / `error`。

## 与 mock 的区别

| 维度 | mock（`scripts/demo.py`） | 真实闭环（`scripts/real_task_demo.py`） |
| --- | --- | --- |
| 观察 | 假帧差分 + FIM stub | `MacOSScreenBackend.capture()` 真实截屏 + `ax_snapshot` 前台 App/窗口/元素摘要 |
| 规划 | 固定码本动作 | `ScriptedPlanner` 脚本动作组，或 `DeepSeekPlanner`（截图 base64 + AX 摘要 → JSON 动作） |
| 执行 | 内存模拟 | `MacOSActionBackend.execute()` → `thunder-agentd` 的 `exec` RPC（CGEvent / AX / open_app） |
| 安全 | 无策略拦截 | 每个动作先过 `PolicyEngine`；`CONFIRM_*` / `DENY` 一律拒绝，危险动作不会到达 daemon |
| 取消/预算 | orchestrator epoch / budget | `EpochManager` token 贯穿每步并传入 `execute(epoch=...)`；`BudgetLedger` 限制步数/token/成本 |
| 验收 | fake LLM 判定 | `AXVerifier` 读取动作后的真实 AX 快照（如计算器显示 `408`、TextEdit 文本包含指定内容） |
| 日志 | `logs/demo-events.jsonl` | `logs/real-task/<run-id>.jsonl` + `logs/real-task/screenshots/` |

## 文件与入口

| 文件 | 作用 |
| --- | --- |
| `services/agent/real_loop.py` | `RealObserver`、`ScriptedPlanner`、`DeepSeekPlanner`、`AXVerifier`、`RealLoop`、`RealEventLogger`、`calc_script` / `textedit_script` |
| `scripts/real_task_demo.py` | 真实任务一键运行（默认计算器 12*34=408，`--task textedit` 可选） |
| `services/agent/tests/test_real_loop.py` | fake daemon 覆盖动作序列、AX 验收通过/失败、预算超限、策略拒绝、取消、选择器解析 |
| `docs/real-loop.md` | 本文档 |

`ScriptedPlanner` 支持多步动作组：`open_app` / `type` / `key` / `click` / `ax_press` / `ax_set_value` / `wait`。AX 动作的 `element_id` 支持从最新 AX 摘要解析的写法，例如 `"@role=AXTextArea"`、`"@description=7"`，避免脚本硬编码元素 id。

## 运行与实测记录

前置：`swift build --package-path native`，并在「系统设置 → 隐私与安全性」授予运行 daemon 的宿主进程屏幕录制、辅助功能、输入监控权限。

### 计算器任务（默认，实测 PASS）

```bash
uv run python scripts/real_task_demo.py --run-id calc-demo
```

实测输出（本机 macOS，真实 daemon 路径 `/Users/zzy/code/thunder-agent/native/.build/arm64-apple-macosx/debug/thunder-agentd`）：

```text
=== Thunder Agent 真实闭环任务 ===
task: 打开计算器，计算 12*34 并验证结果为 408
daemon: /Users/zzy/code/thunder-agent/native/.build/arm64-apple-macosx/debug/thunder-agentd
planner: ScriptedPlanner
log: /Users/zzy/code/thunder-agent/logs/real-task/calc-demo.jsonl
[calc-demo e1] observe(pre) step=1 shot=.../logs/real-task/screenshots/calc-demo-step01-pre.png app=文本编辑 window=未命名2 elements=40 (1470.71ms)
[calc-demo e1] plan actions=[{"type": "open_app", "bundle_id": "com.apple.calculator"}, {"type": "wait", "ms": 900}, {"type": "key", "key": "escape"}] done=False reason='scripted step 1/2' (0.14ms)
[calc-demo e1] action {"type": "open_app", "bundle_id": "com.apple.calculator"} -> ok=True code=None (454.61ms)
[calc-demo e1] action {"type": "wait", "ms": 900} -> ok=True code=None (901.58ms)
[calc-demo e1] action {"type": "key", "key": "escape"} -> ok=True code=None (80.96ms)
[calc-demo e1] observe(post) step=1 shot=.../logs/real-task/screenshots/calc-demo-step01-post.png app=计算器 window=计算器 elements=40 (800.64ms)
[calc-demo e1] verify PASS=False reason="AX 文本中没有等于 '408' 的值" (4.94ms)
[calc-demo e1] observe(pre) step=2 shot=.../logs/real-task/screenshots/calc-demo-step02-pre.png app=计算器 window=计算器 elements=40 (370.64ms)
[calc-demo e1] plan actions=[{"type": "type", "text": "12*34"}, {"type": "key", "key": "return"}, {"type": "wait", "ms": 300}] done=False reason='scripted step 2/2' (0.02ms)
[calc-demo e1] action {"type": "type", "text": "12*34"} -> ok=True code=None (86.24ms)
[calc-demo e1] action {"type": "key", "key": "return"} -> ok=True code=None (45.62ms)
[calc-demo e1] action {"type": "wait", "ms": 300} -> ok=True code=None (302.92ms)
[calc-demo e1] observe(post) step=2 shot=.../logs/real-task/screenshots/calc-demo-step02-post.png app=计算器 window=计算器 elements=40 (349.75ms)
[calc-demo e1] verify PASS=True reason='AX 状态符合预期' (0.98ms)
[calc-demo e1] run_done status=done steps=2 actions=6 passed=True (4917.89ms)

=== 结果 ===
{
  "run_id": "calc-demo",
  "task": "打开计算器，计算 12*34 并验证结果为 408",
  "status": "done",
  "steps": 2,
  "actions_executed": 6,
  "passed": true,
  "verify": {"pass": true, "reason": "AX 状态符合预期", ...},
  "event_log_path": ".../logs/real-task/calc-demo.jsonl",
  "error": null,
  "elapsed_ms": 4917.89
}

RESULT: PASS
```

关键点：第一步动作执行后 `verify` 为 `False`（计算器尚无 408），第二步 `type "12*34"` + `return` 后从 AX 读回 `408`，`verify` 才 `PASS=True`——验收依据是 AX 文本而非动作 `ok`。

### TextEdit 任务（实测 PASS）

```bash
uv run python scripts/real_task_demo.py --task textedit --run-id textedit-check2
```

实测输出摘要：

```text
[textedit-check2 e1] action {"type": "ax_set_value", "element_id": "e4", "text": "Thunder Agent 真实闭环验证", "selector": "@role=AXTextArea"} -> ok=True code=None (216.39ms)
[textedit-check2 e1] observe(post) step=2 ... app=文本编辑 window=未命名2 elements=40 (1570.94ms)
[textedit-check2 e1] verify PASS=True reason='AX 状态符合预期' (8.11ms)
[textedit-check2 e1] run_done status=done steps=2 actions=6 passed=True (13324.61ms)
RESULT: PASS
```

### 单元测试

```bash
uv run pytest services/agent/tests/test_real_loop.py -v
```

实测：`9 passed in 6.34s`（使用 fake daemon，不依赖真实屏幕/权限）。

## DeepSeekPlanner 配置

```bash
export DEEPSEEK_API_KEY="sk-..."
export DEEPSEEK_MODEL="deepseek-flash"   # 可选，默认 deepseek-flash
uv run python scripts/real_task_demo.py --planner deepseek
```

- 使用 `services/agent/llm.py` 的 `LLMClient.complete_json`，消息包含任务、AX 摘要、最近历史，以及截图的 base64（`user_message_with_images`）。
- 模型返回 `{"done": bool, "reason": str, "actions": [...]}`，动作类型与 `ScriptedPlanner` 相同；usage/cost 会计入 `BudgetLedger`。
- 未设置 `DEEPSEEK_API_KEY` 时构造 `DeepSeekPlanner()` 会抛出 `DeepSeekPlannerUnavailable`，错误信息给出设置方法并提示回退 `ScriptedPlanner`；也可传入 `fallback_planner=ScriptedPlanner(...)` 在无 key 时自动回退（`last_error` 保留原因）。

## 已知风险与边界

- 依赖真实前台焦点与 UI 就绪时间；脚本中需要 `wait`，不同机器/窗口状态可能需要调整等待时长。
- TextEdit 的 `type` 注入在部分 macOS 版本对 `AXTextArea` 不生效，因此 `textedit_script` 使用 `ax_set_value` + AX 选择器；真实场景可优先使用 AX 动作。
- 未授权时 `scripts/real_task_demo.py` 会打印缺失权限及系统设置指引并以非零退出码结束；`ax_snapshot` 失败时验收会明确失败而非误判通过。
- 当前策略引擎默认规则未覆盖 `open_app` / `ax_press`，`real_loop` 将其映射到低风险 `focus` / `click` 动作评估；其他未映射动作按 fail-closed 拒绝。
