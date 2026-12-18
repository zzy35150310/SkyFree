# thunder-agent（雷霆桌面智能体）

私有、闭源的 macOS 桌面操控 Agent。对标 OpenAI Skydive，但：
- 中国大陆可用（DeepSeek / 通义 / 豆包 / 智谱 / 本地 Ollama 可切换）
- 低成本：本地 24fps 帧差分 + 本地帧意图模型（FIM）+ 极低 token 动作码本
- 多虚拟光标并行 + 子智能体 Worker 池（非思考）+ DeepSeek 思考验收
- 全程可接管、敏感动作原生确认

## 目录
- `training/` 本地帧意图模型（FIM）数据生成、训练、评估、导出
- `runtime/` 帧差分、变化区裁剪、动作码本、运动解码、多光标调度
- `services/agent/` Python 编排侧车（Worker 池 + 验收 Agent + 成本账本）
- `packages/protocol/` JSON Schema
- `docs/` 架构与路线图

## 快速开始
```bash
uv sync && uv run pytest              # 182 tests
uv run python scripts/demo.py         # 端到端 mock 流水线
uv run python scripts/eval_demo.py    # 20 条回归任务（mock）
uv run python scripts/realscreen_demo.py   # 真实屏幕采集 + 差分 + FIM
uv run python scripts/permissions_check.py # macOS 权限自检
```

## 当前状态
- FIM：276K 参数，合成验证 change 1.000 / component 0.970 / intent 1.000；真实 1408×881 截屏 CPU ~18–20ms
- 原生 daemon：`cd native && swift build`（ScreenCaptureKit / AX / CGEvent / 热键）
- 菜单栏 App：`cd apps/macos && swift build`
- 训练：`cd training && uv sync --extra dev && uv run pytest`（33 tests）
- 评测：`uv run pytest evals/tests`（23 tests）
- 真实 DeepSeek：`export DEEPSEEK_API_KEY=... && uv run python scripts/deepseek_smoke.py`
- 权限：当前机器屏幕录制已授权；辅助功能/输入监控待手动授权（见 `docs/permissions.md`）
