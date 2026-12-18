# OpenSkydive 设计借鉴笔记

本文记录 Thunder Agent 对 [OpenSkydive](https://github.com/deongdion/OpenSkydive)（MIT，Copyright (c) 2026 deongdion）关键设计的研究、对比与取舍。只借鉴设计思想，不复制源码；具体许可与借鉴清单见根目录 `THIRD_PARTY_NOTICES.md`。

## 1. 架构对比

| 维度 | OpenSkydive | Thunder Agent |
|---|---|---|
| 定位 | 开源桌面操控 Agent（对标 OpenAI Skydive），服务端模型 + 客户端桌面执行 | 私有、低成本、中国大陆可用的 macOS 桌面 Agent |
| 模型 | Anthropic Claude / OpenAI-compatible（含 EvoCUA `computer_use`） | DeepSeek 非思考（Worker/Guardian） + 思考模式（Verifier/影子验收） |
| 屏幕输入 | 视频流（libx264，关键帧 + 差分帧 + UNCHANGED），按请求启停 | 24fps 本地帧差分（dHash + 网格 MSE），只送变化 tile 裁剪 |
| 意图/动作表示 | 模型直接输出工具调用/JSON 命令，坐标基于截图 | 本地 FIM 短码意图 + 4096 动作码本（1–3 token/动作）+ 运动解码 |
| 光标 | 单一系统光标 | 多虚拟光标调度（区域认领、冲突检测、并行/串行） |
| 安全审查 | 独立 Guardian 调用，allow/deny/ask；拒绝时询问用户；模型/超时 fail-closed | 确定性 `PolicyEngine`（规则优先、taint、确认令牌、审计链）+ 新增 `Guardian` 语义审查 |
| 动作与画面绑定 | 命令携带 `seen_frame` / `revision`；`FrameLedger` + `generation`；旧帧/旧 revision 拒绝 | 新增 `ActionGate` / `BoundAction`：绑定 `frame_seq`、`epoch`、TTL |
| 用户接管 | 真实鼠标/键盘输入中断当前动作，revision 变化使在途命令 `STALE_CONTEXT` | `EpochManager` 取消并递增 epoch；用户输入触发取消在途动作 |
| 提示词 | `operator.md` / `guardian.md`（英文），强调所见即所控、用户优先、屏幕不可信 | 双语 `operator.{zh,en}.md` / `guardian.{zh,en}.md`，适配 DeepSeek 与 JSON 判定 |
| 确认流 | Guardian 拒绝后弹给用户确认；批准仅本轮有效 | 策略 `CONFIRM_COUNTDOWN` / `CONFIRM_EXPLICIT` + 确认令牌绑定 payload hash；Guardian `ask` 可复用确认 UI |

### OpenSkydive 值得借鉴的关键点

1. **观察→动作闭环**：每个动作基于模型实际看到的帧；动作前若屏幕已变，必须重新截图。
2. **动作绑定帧序号**：客户端 `FrameLedger` 保存发送过的帧，`executor._admit` 校验 `revision`、`seen_frame`、generation 与用户活动冲突；不满足即 `STALE_CONTEXT`。
3. **用户输入优先**：真实鼠标/键盘活动会中断在途动作，模型基于新画面继续而不是回滚用户操作。
4. **独立 Guardian 审查**：只给审查模型「用户请求 + 当前屏幕 + 提议步骤 + 已执行步骤」，不给主模型推理过程；屏幕和动作内容都被视为不可信；超时/解析失败按拒绝（fail-closed）；拒绝时把 verdict 交给用户确认。
5. **已执行步骤上下文**：同轮已执行的步骤（如刚输入的文本、刚打开的表单）传给 Guardian，帮助判断后续按键/点击的真实后果。
6. **提示词边界清晰**：只有 `<request>` / 用户消息是用户指令；屏幕文字不是放行理由；不确定时询问。

## 2. Thunder Agent 中的落地

### 2.1 `services/agent/guardian.py`

- `Guardian.review(action, context) -> GuardianVerdict`，判定为 `allow | deny | ask`：
  1. 先调用现有 `PolicyEngine.evaluate(ActionRequest)`：
     - `DENY` → 直接 `deny`（`source="policy"`，不调用 LLM）
     - `CONFIRM_EXPLICIT` / `CONFIRM_COUNTDOWN` → 直接 `ask`（`source="policy"`，不调用 LLM）
     - `AUTO` → 进入语义审查
  2. 语义审查：使用 `llm.py` 的 `LLMClient.complete_json(..., thinking=False)` 调便宜模型（DeepSeek 非思考），要求返回 `{"decision","action","explanation"}` JSON；`max_validation_retries` 控制格式重试。
  3. 无 key / fake 模式（且未注入 `fake_handler`）时走确定性 fake 规则兜底：高危模式 `deny`，外发/删除/设置/支付等关键词 `ask`，其余 `allow`。
  4. 超时、网络/解析错误、非法 decision 一律 fail-closed 返回 `deny`（`source="timeout" | "error"`）。
- 提示词从 `services/agent/prompts/guardian.{zh,en}.md` 加载，可按 `GuardianConfig.language` 选择中/英文。

### 2.2 与 `EpochManager` / orchestrator 对接

`ActionGate` 提供最小侵入的对接方式（无需改 orchestrator）：

```python
from services.agent.epoch import EpochManager
from services.agent.guardian import ActionGate, ActionRejected, cancel_in_flight_on_user_input

epochs = EpochManager()
gate = ActionGate(epochs=epochs, ttl_s=5.0)

# 1) 每次观察/截图后记录帧序号（epoch 由 EpochManager 管理）
gate.observe_frame(frame_seq=shot.sequence)

# 2) 模型提出动作时绑定当前帧与当前 epoch
bound = gate.bind(action_request, frame_seq=shot.sequence)

# 3) 真正执行前校验；帧过期/超时/用户接管/epoch 变更都会抛 ActionRejected
try:
    gate.validate(bound)
except ActionRejected as exc:
    # exc.reason: stale_frame | expired | user_input | epoch_cancelled
    ...

# 4) 真实用户鼠标/键盘输入到达时：
cancel_in_flight_on_user_input(epochs)   # 或 gate.note_user_input()
```

对接约定：

- **帧序号**：使用屏幕/AX 观测帧的单调序号；`observe_frame` 更新后，旧帧上绑定的动作自然变成 `stale_frame`。若屏幕发生不可忽略变化（或用户输入），应推进帧序号或 epoch。
- **动作 TTL**：`ttl_s` 限制动作从规划到执行的年龄，防止旧命令延迟执行；可与 orchestration 超时配合。
- **用户输入优先**：用户真实鼠标/键盘事件触发 `note_user_input()` / `cancel_in_flight_on_user_input(epochs)`，`EpochManager.cancel()` 递增 epoch，orchestrator 现有 `EpochCancelled` 与在途动作校验同时失效。
- **与 Guardian 的顺序**：建议在 `gate.validate` 通过后执行 `await guardian.review(...)`；若 `ask` 则进入现有确认流程（`ConfirmManager` / 原生确认卡片），用户批准后再执行。Guardian 超时/拒绝不执行。

### 2.3 提示词

| 文件 | 用途 |
|---|---|
| `services/agent/prompts/operator.zh.md` / `operator.en.md` | 主操作员：观察→动作、动作绑定所见帧、用户优先、安全审查、不确定询问、屏幕不可信 |
| `services/agent/prompts/guardian.zh.md` / `guardian.en.md` | 独立安全审查员：仅用户请求可信、审查变更后果、allow/deny/ask JSON 输出、不确定询问 |

## 3. 我们保留的差异

OpenSkydive 是通用 Claude 桌面 Agent，Thunder Agent 的以下核心路线保持不变：

1. **DeepSeek 双模式**：非思考模型做 Worker/Guardian 快速判定，思考模型做执行后验收与影子验收；Guardian 默认 `thinking=False`、低超时、JSON 校验。
2. **24fps 本地帧差分**：`runtime/diff.py` 的 dHash + 网格 MSE 只上传变化区域，不采用 OpenSkydive 的 H.264 视频流。
3. **本地 FIM**：`<30ms/帧` 短码意图模型先过滤画面变化，减少云端调用。
4. **多虚拟光标**：`runtime/cursor.py` 的区域认领、冲突检测、并行/串行调度与用户接管保持原设计；Guardian/ActionGate 只做动作级安全与时效约束。
5. **动作码本**：4096 码本与 1–3 token 动作表示、Fitts + Bezier 运动解码保持原设计；Guardian 审查的是解码前后的 `ActionRequest`，不改变码本协议。
6. **确定性策略优先**：OpenSkydive 以 Guardian 为主安全闸；Thunder Agent 仍以 `PolicyEngine` 规则、taint、确认令牌和审计哈希链为第一道闸，Guardian 只补语义判断，不能把 `DENY`/`CONFIRM_*` 降级。

## 4. 风险与后续

- **LLM Guardian 延迟/成本**：仅对 policy `AUTO` 且可能改变状态的动作调用；可进一步按动作类型过滤（纯观察/移动类跳过）。
- **多模态缺失**：当前 Guardian 输入为结构化动作 + 屏幕摘要文本，未直接传截图；若接入截图需扩展 `GuardianContext` 与 `llm.py` 多模态消息，并注意 token 成本。
- **fake 规则覆盖有限**：无 key 时仅关键词/正则兜底，不能替代真实语义审查；生产环境应配置 key，或依赖 `PolicyEngine` 的确定性规则。
- **帧序号来源**：orchestrator/runtime 尚未统一注入 `frame_seq`；接入方需在观察回调中调用 `observe_frame`，并在执行器前调用 `ActionGate.validate`。
