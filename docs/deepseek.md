# DeepSeek 真实接入指南

本文档对应 `services/agent/llm.py` 的 OpenAI 兼容 HTTP 适配器，参数与价格按 **2026-12 DeepSeek 官方文档**核实：

- 首次调用：<https://api-docs.deepseek.com/zh-cn/>
- 模型与价格：<https://api-docs.deepseek.com/zh-cn/quick_start/pricing/>
- 思考模式：<https://api-docs.deepseek.com/zh-cn/guides/thinking_mode>
- Chat Completions：<https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/>

> 工具调用与图片内容块的组织方式参考了 OpenSkydive 的
> `openskydive/server/model/compatible.py`、`computeruse.py`（MIT License,
> Copyright (c) 2026 deongdion），本项目为独立实现。

## 1. 配置

最小配置（环境变量）：

```bash
export DEEPSEEK_API_KEY="sk-..."
# 可选，覆盖默认地址
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
```

代码中：

```python
from services.agent.llm import LLMClient, LLMConfig, user_message_with_images

# Worker：非思考 + 视觉模型
worker_cfg = LLMConfig.preset("deepseek", api_key=os.environ["DEEPSEEK_API_KEY"], thinking=False)
worker_cfg.input_cost_per_mtok = 1.0          # 空闲时段缓存未命中输入价（元/百万 tokens）
worker_cfg.cache_hit_input_cost_per_mtok = 0.02
worker_cfg.output_cost_per_mtok = 4.0

# Verifier：思考 + 纯文本模型
verifier_cfg = LLMConfig.preset("deepseek", api_key=os.environ["DEEPSEEK_API_KEY"], thinking=True)
verifier_cfg.input_cost_per_mtok = 4.5
verifier_cfg.cache_hit_input_cost_per_mtok = 0.15
verifier_cfg.output_cost_per_mtok = 13.5
```

要点：

- `base_url` 默认 `https://api.deepseek.com`，适配器会自动拼接 `/chat/completions`。
  若配置里已带 `/chat/completions` 则不会重复拼接；兼容 `.../v1` 前缀。
- 未设置 `api_key` 或 `base_url` 为 `fake://` 时自动进入离线 fake 模式，不发起网络请求。
- `LLMConfig` 还支持：`timeout_s`、`max_retries`、`retry_backoff_s`、`retry_max_backoff_s`、
  `stream`、`reasoning_effort`、`max_tokens`、`temperature`。
- `LLMUsage` 会解析并回传：
  `prompt_tokens`、`completion_tokens`、`total_tokens`、
  `cache_hit_tokens`（`prompt_cache_hit_tokens` / `prompt_tokens_details.cached_tokens`）、
  `cache_miss_tokens`、`reasoning_tokens`（`completion_tokens_details.reasoning_tokens`）。
- 成本按配置单价计算并写入 `LLMResponse.cost_usd`（字段名为兼容保留，实际币种取决于你配置的单价，
  可直接填人民币价格）。计算方式：
  `cache_hit * cache_hit_price + cache_miss * input_price + completion * output_price`（除以 1e6）。
  若未设置 `cache_hit_input_cost_per_mtok`，缓存命中按普通输入价计费。
- 注意：`services/agent/cli.py` 中目前仍写有旧版 `0.27/1.10` 单价；真实计费前请按下方价格表更新或
  在自定义 `LLMClient` 中配置。

## 2. 模型选择与价格（2026-12 官方页面）

| 模型 | 模式 | 视觉 | JSON / Tool Calls | 上下文 / 输出 |
|---|---|---|---|---|
| `deepseek-flash`（V4.1-Flash-1214） | 支持非思考与思考（默认开启） | 支持 | 支持 | 1M / 最大 384K |
| `deepseek-v4-pro`（V4-Pro-0813） | 支持非思考与思考（默认开启） | 不支持 | 支持 | 1M / 最大 384K |

价格单位：**元 / 百万 tokens**。空闲时段为高峰时段的一半；北京时间周一至周五（不含法定节假日）
9:00-12:00、14:00-18:00 为高峰，其余为空闲时段。

| 模型 | 缓存命中输入（空闲 / 高峰） | 缓存未命中输入（空闲 / 高峰） | 输出（空闲 / 高峰） |
|---|---|---|---|
| `deepseek-flash` | 0.02 / 0.04 | 1.0 / 2.0 | 4.0 / 8.0 |
| `deepseek-v4-pro` | 0.15 / 0.30 | 4.5 / 9.0 | 13.5 / 27.0 |

选择建议：

- **规划 Worker**：`deepseek-flash`，`thinking=False`（非思考）。延迟低、便宜，且支持截图
  （`image_url`）。Worker 输出用 `complete_json(..., json_mode=True)` 强制 JSON。
- **验收 Verifier**：`deepseek-v4-pro`，`thinking=True`（思考）。只传文本摘要/观察结果与动作结果，
  不传图片；`Verifier` 默认 `thinking=True` 且系统提示要求只输出 JSON。
- `deepseek-flash` 也可用于需要思考的轻量校验；`deepseek-v4-pro` 不要用于图片输入。

## 3. 请求参数细节

### 思考开关

官方 OpenAI 格式参数为顶层 `thinking`：

```json
{"thinking": {"type": "enabled"}}   // 或 {"type": "disabled"}
```

适配器在 `thinking=True/False` 时自动发送对应字段；未指定且 `config.thinking is None` 时不发送
（使用服务端默认，DeepSeek 默认开启）。可选 `reasoning_effort` 取值 `none/low/high/max`。
思考模式下 `temperature` 等参数会被服务端忽略（不会报错）。

### 图片（仅 `deepseek-flash`）

使用 OpenAI 兼容内容块，图片以 base64 data URL 发送：

```python
messages = [
    user_message_with_images("描述当前屏幕", [b"...png bytes...", "/path/shot.png"]),
]
```

生成的结构：

```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "描述当前屏幕"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "auto"}}
  ]
}
```

支持 `bytes`、本地文件路径、`http(s)://` URL、`data:` URL；`image_part()` /
`image_data_url()` 可单独使用。`detail` 支持 `low/high/original/auto`。也支持简写
`{"type": "image", "image": ...}` 自动归一化。

### JSON 强制输出与工具调用

- JSON 模式：`complete(..., json_mode=True)` 或 `complete_json(...)` 会发送
  `response_format: {"type": "json_object"}`。官方要求 prompt 中必须出现 “JSON” 字样，
  否则可能返回空白内容；`complete_json` 会在解析失败时追加纠正消息并重试。
- 工具调用：`complete(..., tools=[...], tool_choice="auto")` 透传 OpenAI 兼容 `tools` /
  `tool_choice`；响应中的 `tool_calls` 与 `reasoning_content` 会解析到 `LLMResponse`。
  注意：思考模式 + tools 的多轮工具调用需要把历史 assistant 的 `reasoning_content`
  一并回传，否则 API 可能返回 400；思考模式下不支持 `tool_choice="required"` 或指定具体函数。

### 流式输出

设置 `LLMConfig.stream=True` 或调用 `complete(..., stream=True)` 时发送 `stream: true` 与
`stream_options: {"include_usage": true}`，适配器解析 SSE 增量并聚合 `content`、
`reasoning_content`、`tool_calls` 与最终 `usage`，返回同一个 `LLMResponse`。

### 重试与超时

- 超时（`timeout_s`）、连接/传输错误、HTTP `429`、HTTP `5xx` 会按指数退避重试
  `max_retries` 次：`retry_backoff_s * 2**attempt`，上限 `retry_max_backoff_s`。
- `429` 响应头带 `Retry-After`（秒数或 HTTP 日期）时，实际等待时间取退避与 `Retry-After` 的较大值。
- 其他 `4xx`（如 400 参数错误、401 鉴权失败）不重试，直接抛出 `LLMHTTPError`。
- 超时最终抛出 `LLMTimeoutError`；HTTP 错误抛出 `LLMHTTPError`（带 `status`、`body`、`retryable`）。
- 每次重试的等待秒数记录在 `client.last_retry_delays`，`LLMResponse.attempts` 为最终尝试次数。

## 4. 用 smoke 脚本验证真实接口

无 key 时会打印用法并以非零码退出（不会联网）：

```bash
uv run python scripts/deepseek_smoke.py
# error: DEEPSEEK_API_KEY is not set.  -> exit 2
```

真实请求：

```bash
export DEEPSEEK_API_KEY="sk-..."

# 文本（deepseek-flash 非思考）
uv run python scripts/deepseek_smoke.py --model deepseek-flash --thinking off

# 思考模型
uv run python scripts/deepseek_smoke.py --model deepseek-v4-pro --thinking on --prompt "9.11 和 9.8 哪个大？"

# 图片（仅 deepseek-flash）
uv run python scripts/deepseek_smoke.py --image screenshot.png --prompt "描述这张截图"

# JSON 输出 / 流式
uv run python scripts/deepseek_smoke.py --json --prompt '只输出 JSON：{"ok":true}'
uv run python scripts/deepseek_smoke.py --stream
```

脚本会打印请求地址、模型、思考开关、响应内容、`reasoning_content`（如有）、`tool_calls`（如有）、
usage、可选成本与耗时。可通过环境变量提供单价以验证成本计算：

```bash
export DEEPSEEK_INPUT_COST_PER_MTOK=1.0
export DEEPSEEK_CACHE_HIT_COST_PER_MTOK=0.02
export DEEPSEEK_OUTPUT_COST_PER_MTOK=4.0
```

## 5. 离线测试

`services/agent/tests/test_llm_live.py` 使用标准库 `http.server` 启动本地 mock
OpenAI 兼容服务，完全离线验证：请求体（模型名、`thinking` 开关、`image_url` base64、JSON 模式、
tools）、`5xx`/`429` 重试与 `Retry-After` 退避、`4xx` 不重试、usage 解析、缓存命中成本、
流式 SSE 聚合与超时。

```bash
uv run pytest services/agent/tests/test_llm_live.py
```

## 6. 已知风险

- 价格与模型版本可能变动，上线前请复核官方价格页；当前 CLI 内置单价为旧值，需同步调整。
- 官方 `deepseek-flash` 思考模式默认开启；若调用方未显式设置 `thinking=False`，成本与延迟会上升。
- 思考模式下 `temperature` 不生效；多轮工具调用必须回传 `reasoning_content`。
- 图片输入只支持 `deepseek-flash`，且会显著增加 prompt tokens；建议用 `detail="low"` 或压缩截图。
- `cost_usd` 只是按配置单价估算，未考虑高峰/空闲时段自动切换、缓存命中实际计费差异与安全审核
  token 等细节。
