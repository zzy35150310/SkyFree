# thunder-agent v3 架构

## 目标

做一个**私有、闭源、中国大陆可用、低成本**的 macOS 桌面操控 Agent，对标 OpenAI Skydive：

- 24fps 本地帧差分，只把变化区送入模型
- 本地帧意图模型（FIM）以 <30ms/帧 输出短码意图
- 极低 token 动作码本（1–3 token/动作）替代 JSON 坐标
- 多虚拟光标并行 + 子智能体 Worker 池（非思考）
- DeepSeek 思考模型做执行后验收与影子验收
- 全程可接管、敏感动作原生确认

## 总流水线

```mermaid
flowchart LR
  CAP["ScreenCaptureKit<br/>24fps + AX diff"] --> DIFF["本地帧差分<br/>dHash + 网格 MSE"]
  DIFF -->|无变化| DROP["丢弃"]
  DIFF -->|变化 tile| MERGE["连通域合并 + 裁剪"]
  MERGE --> FIM["本地帧意图模型 FIM<br/><30ms · 非思考"]
  FIM -->|短码意图| BIG["DeepSeek 大模型<br/>规划/决策"]
  BIG -->|动作码 1-3 token| DEC["本地动作解码器<br/>Fitts + Bezier 60-120Hz"]
  DEC --> MC["多虚拟光标调度器"]
  MC --> EXEC["AXPress 并行 / CGEvent 串行"]
  EXEC --> VER["DeepSeek 思考验收<br/>执行后 + 影子"]
  VER -->|失败| BIG
```

## 模块职责

| 模块 | 位置 | 职责 |
|---|---|---|
| FIM 训练 | `training/` | 合成/真实数据、模型、训练、评估、导出 |
| 帧差分 | `runtime/diff.py` | 24fps 变化检测、tile 合并、最新帧信箱 |
| 裁剪/画布 | `runtime/crop.py` | 场景画布增量更新、变化块裁剪 |
| 动作码本 | `packages/protocol/codebook.py` | 4096 码本编解码、JSON Schema |
| 运动解码 | `runtime/motion.py` | Fitts 时长、Bezier 轨迹、抖动 |
| 多光标 | `runtime/cursor.py` | 区域认领、冲突检测、并行/串行调度、用户接管 |
| Worker 池 | `services/agent/workers/` | 并发、超时、去重、DeepSeek 非思考调用 |
| 验收 Agent | `services/agent/verifier.py` | DeepSeek 思考模式验收、影子验收 |
| 编排器 | `services/agent/orchestrator.py` | 状态机、epoch 取消、预算账本、JSONL 日志 |

## 安全边界

- Worker 只提议动作，不直接执行；执行由原生守护进程策略引擎放行。
- 屏幕内容视为不可信数据（T2），Worker 输出必须通过 JSON Schema + 策略校验。
- 删除/支付/发送/安装/系统设置/密码框走确认卡片；高风险不可记忆放行。
- 用户真实鼠标/键盘输入优先，触发全部虚拟光标暂停。

## 成本模型

- FIM 本地推理：零 API 费。
- 大模型：每步约 100–400 token；整任务约 ¥0.01–0.1（经济档）。
- 预算硬上限：步数 ≤25、金额上限（经济 ¥0.2 / 均衡 ¥1 / 质量 ¥3），超限暂停。
