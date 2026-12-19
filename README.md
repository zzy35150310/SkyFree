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
uv sync && uv run pytest              # 225 tests
uv run python scripts/demo.py         # 端到端 mock 流水线
uv run python scripts/real_task_demo.py    # 真实闭环任务（计算器 12*34=408）
uv run python scripts/eval_demo.py    # 20 条回归任务（mock）
uv run python scripts/realscreen_demo.py   # 真实屏幕采集 + 差分 + FIM
uv run python scripts/overlay_demo.py      # 屏幕标注叠加层
uv run python scripts/voice_demo.py        # 本地语音 TTS/ASR
uv run python scripts/permissions_check.py # macOS 权限自检
uv run python scripts/agent_pipeline_smoke.py  # 连续视频小模型 + 子智能体 + Ollama 回退冒烟（不执行动作）
```

## 当前状态
- FIM：276K 参数，合成验证 change 1.000 / component 0.970 / intent 1.000；真实 1408×881 截屏 CPU ~18–20ms
- 原生 daemon：`cd native && swift build`（ScreenCaptureKit / AX / CGEvent / 热键）
- 菜单栏 App：`cd apps/macos && swift build`
- 训练：`cd training && uv sync --extra dev && uv run pytest`（33 tests）
- 评测：`uv run pytest evals/tests`（23 tests）
- 真实 DeepSeek：`export DEEPSEEK_API_KEY=... && uv run python scripts/deepseek_smoke.py`
- 真实闭环：`uv run python scripts/real_task_demo.py` 实测 PASS（计算器 12*34=408，截屏 + AX 验收）；`--task textedit` 亦通过；fake daemon 单测 `uv run pytest services/agent/tests/test_real_loop.py`（9 tests）；详见 `docs/real-loop.md`
- 权限：当前机器屏幕录制/辅助功能/输入监控/麦克风均已授权（见 `docs/permissions.md`）
- 屏幕标注：`overlay_show` / `overlay_clear` 原生透明叠加层（框/箭头/标签/点），`docs/overlay.md`
- 真实语音：`say` TTS（Tingting）+ `thunder-voice`（Speech framework 文件/麦克风 ASR），`docs/voice-real.md`
- 菜单栏 App：已接通真实 daemon（ping/权限/演示任务/确认卡片占位），`--selftest` 通过，`docs/menubar.md`
- 独立主窗口 App **SkyFree**：液态玻璃模糊背景、对话式界面、小窗模式（⌘⇧M）、中/英切换；`docs/ui.md`
- 打包：`./scripts/build_dmg.sh` 生成 `dist/SkyFree.app` 与 `dist/SkyFree-0.1.0.dmg`（adhoc 签名）
- 输入快捷键：主窗口输入框 **回车直接发送**、Shift+回车换行、**长按空格说话**（松开发送，轻点仍是空格；中文输入法组字时不拦截）；走 daemon `voice_start/voice_partial/voice_stop` 实时识别
- 连续视频小模型：`runtime/video_stream.py` 后台 2fps 连续采样 → 帧差分 + 本地意图标签 → 时间线文本 + 抽帧条图片喂给大模型，`docs/video-stream.md`
- 大模型多子智能体：`services/agent/subagents.py` 默认并行派发 ax/vision/motion/risk 四个侦察子智能体，Lead 可 `spawn` 追加临时子智能体，`docs/subagents.md`
- 本地回退：DeepSeek 余额不足/401/网络不通时自动切换到本机 Ollama（优先 `qwen3:0.6b`，`SKYFREE_OLLAMA_MODEL` 可覆盖），全程离线可用
