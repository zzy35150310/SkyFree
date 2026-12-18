# Thunder Agent CLI 端到端 Demo

一条命令打通完整流水线：

**截帧 → 帧差分 → FIM 意图 → Worker 池规划（非思考）→ 动作码本 → 运动轨迹 → 多光标调度 → 执行 → 思考验收 → JSONL 日志**

## 快速开始（离线 mock + fake LLM）

```bash
uv run python -m services.agent.cli run --task "click the primary action button"
```

或直接运行一键演示脚本（无外部依赖，含断言）：

```bash
uv run python scripts/demo.py
```

演示日志默认写入 `logs/demo-events.jsonl`。

## 命令参数

```bash
python -m services.agent.cli run \
  --task "..." \
  [--backend mock|native] \
  [--provider fake|deepseek] \
  [--max-steps N] \
  [--budget "steps=5,tokens=5000,cost=0.5"] \
  [--max-tokens N] [--max-cost USD] \
  [--once] \
  [--log PATH] \
  [--fim PATH] \
  [--native-bin PATH]
```

| 参数 | 说明 |
| --- | --- |
| `--task` | 任务描述（必填） |
| `--backend` | `mock`（内存模拟屏幕/执行器，默认）或 `native`（`thunder-agentd` 子进程） |
| `--provider` | `fake`（脚本化 LLM，默认）或 `deepseek`（真实 DeepSeek） |
| `--max-steps` | 最大步数，超过后进入 `paused_budget` |
| `--budget` | JSON 或 `key=value` 逗号列表：`steps/max_steps`、`tokens/max_tokens`、`cost/max_cost_usd` |
| `--max-tokens` / `--max-cost` | 单独覆盖 token / 美元预算 |
| `--once` | 单步调试：最多执行 1 步（预算被压到 1，便于观察 observe/plan/execute/verify） |
| `--log` | JSONL 事件日志路径；默认 `logs/events-<时间>-<pid>.jsonl` |
| `--fim` | FIM checkpoint（`.pt`）或 ONNX（`.onnx`）路径；不传则使用 `FIMStub` 规则版 |
| `--native-bin` | `thunder-agentd` 可执行文件路径；也可用环境变量 `THUNDER_AGENTD` 或 PATH |

退出码：`0` 成功（done），`2` 预算暂停（paused_budget），`3` 取消，`1` 错误。

## 输出内容

- 每步进度：`[observe]`（帧号/变化区/FIM 意图）、`[plan]`（解码后的动作码本）、`[execute]`（动作码/光标/区域/运动点数/耗时）、`[verify]`（思考验收结果/token/成本）。
- 最终摘要：状态、步数、token、成本、最后验收结果、JSONL 日志路径。
- JSONL 事件：`run_started / state_changed / observation / plan / action / verify / budget_updated / budget_exceeded / run_paused / run_cancelled / run_done` 等。

## 配置与真实 DeepSeek 接入

设置 API Key 后切换到真实模型：

```bash
export DEEPSEEK_API_KEY=sk-...
uv run python -m services.agent.cli run \
  --task "打开设置并搜索网络" \
  --backend mock \
  --provider deepseek \
  --max-steps 10 \
  --budget "steps=10,tokens=20000,cost=0.5"
```

- 规划 Worker 使用 `deepseek-flash`，`thinking=false`（非思考）。
- 验收 Verifier 使用 `deepseek-v4-pro`，`thinking=true`（思考）。
- 成本按输入 `0.27 USD/Mtok`、输出 `1.10 USD/Mtok` 记入预算账本；超过任一限制会发出 `budget_exceeded` 并暂停。
- 未设置 `DEEPSEEK_API_KEY` 时 `--provider deepseek` 会明确报错退出；离线请使用 `--provider fake`。
- 其余 provider 预设（tongyi/doubao/zhipu/ollama）与成本参数见 `services/agent/config.example.yaml` 与 `services/agent/llm.py`。

## mock 与 native 切换

### mock（默认，离线可跑）

- `MockScreen`：内存 RGB 屏幕，首个 `capture()` 为稳定基线，之后每次捕获应用一条脚本化变化（可传 `changes=[{"region": (x,y,w,h), "color": (r,g,b)}]` 或 callable），供 `runtime.diff` 检测变化区。
- `MockActionBackend`：记录执行动作，点击时可选在屏幕上绘制反馈；支持 `fail_on` 与 `on_execute` 回调用于测试。

### native（真实 macOS 守护进程）

先构建 `native/` 得到 `thunder-agentd`，然后：

```bash
uv run python -m services.agent.cli run \
  --task "..." \
  --backend native \
  --provider fake \
  --native-bin native/.build/debug/thunder-agentd
```

- 协议：stdin/stdout 每行一个 JSON（请求 `{id,type,params}`，响应 `{id,ok,result,error}`，忽略 `type=event` 事件行）。
- `NativeScreenBackend` 调用 `capture`（PNG base64）并解码为 PIL 图像。
- `NativeActionBackend` 把动作码本映射为 native 动作（`click/double_click/right_click/drag/type/key/scroll/wait/ax_press/ax_set_value`）并通过 `exec` 发送，携带 epoch 供取消。
- 内置超时、进程崩溃/EOF 自动重启（默认最多 2 次）；找不到 `thunder-agentd`、超时或 RPC 返回 `ok=false` 时抛出明确的 `NativeBackendError`。
- 注意：native 侧需要屏幕录制/辅助功能权限；`move` 动作只体现在运动轨迹规划中，不发送给 native。

## FIM 推理

- 默认使用 `FIMStub`（纯规则、不依赖 torch/numpy），保证无模型也能跑通 demo。
- `--fim training/checkpoints/fim.pt` 加载 PyTorch checkpoint（需要 torch，建议用 `training/.venv`）。
- `--fim training/outputs/export/fim.onnx` 加载 ONNX（需要 `onnxruntime`，缺失时会给出清晰错误）。
- 文件不存在时抛出 `FileNotFoundError`，提示先训练/导出或改用 `FIMStub`。
- 返回固定结构：`{change_type, component, intent, confidence}`。

## 测试

```bash
# 根目录（runtime + services/agent 测试，含 CLI / 适配器 / FIM stub）
uv run pytest

# FIM checkpoint / 导出相关测试（需要 torch，使用 training/.venv）
cd training && .venv/bin/python -m pytest tests
```
