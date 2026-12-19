# 大模型多子智能体（services/agent/subagents.py）

主模型（Lead）不独自读完所有信息：每一步先并行派出一队子智能体（便宜的非思考模型，走 `WorkerPool`），把各自报告合并后再出动作计划。

## 默认团队（并发上限 4，超时 30s）

| 角色 | 看到什么 | 产出 |
|---|---|---|
| `ax_scout` | AX 摘要 | 目标控件 element_id / 建议动作 |
| `vision_scout` | 抽帧条 + 当前截图 | 屏幕状态、目标位置、下一步建议 |
| `motion_scout` | 连续视频时间线文本 | 是否还在加载/动画、此刻是否适合行动 |
| `risk_scout` | 任务 + 历史 + 观察 | 是否已完成（task_looks_done）、风险等级（risk）、验收看什么 |

每个子智能体只回紧凑 JSON：`{"findings", "suggested_actions"（≤3 个白名单动作）, "confidence", ...}`；失败/超时只作为一条失败报告返回，不阻塞主流程。

## Lead 合并与二次派发

- Lead 的 prompt 里带 `worker_reports`，自己看截图/AX 后输出最终 `actions / done / reason`。
- Lead 也可以回 `{"spawn":[{"role":"...","goal":"..."}], "actions":[], "done":false}` 临时加派子智能体（预设角色或自定义角色），协调器并行跑完再喂回 Lead 做第二次决策（每次 plan 最多一轮 spawn）。
- 每步默认只派一次团队，之后复用报告；`--subagents-every-step` 可每步重派。

## 开关与回退

`general_runner` 默认开启：`--no-subagents` 关闭，`--team ax_scout,vision_scout` 指定角色，`--subagents-every-step`。
DeepSeek 返回 402/401/网络错误时，Lead 和子智能体自动整体切到本地 Ollama（优先 `qwen3:4b`，`SKYFREE_OLLAMA_MODEL` 可覆盖）；Ollama 不读图，`vision_scout` 会自动降级为只读文字线索。

## 测试

```bash
.venv/bin/python -m pytest services/agent/tests/test_subagents.py
```
