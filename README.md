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
uv sync
uv run pytest
```
