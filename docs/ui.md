# SkyFree 桌面端 UI

独立主窗口应用，模仿 Skydive / OpenSkydive 的交互形态，但采用原生 SwiftUI + AppKit 实现。

## 设计

- **液态玻璃 / 高斯模糊**：`VisualEffectBlur`（`NSVisualEffectView` `.hudWindow` + `.behindWindow`）作为窗口背景；`WindowConfigurator` 将窗口设为透明、全尺寸内容、隐藏标题栏；叠加渐变高光与半透明卡片。
- **主窗口**：
  - 顶部：SkyFree 标识、连接状态、运行状态胶囊（空闲/观察中/执行中/聆听中/已暂停）、权限按钮、小窗按钮。
  - 中间：对话/日志流（用户气泡、助手气泡、进度、活动步骤、提示、错误）。
  - 确认卡片：敏感动作出现时在输入区上方展开，显示动作摘要、实际输入文本、拒绝/允许一次。
  - 底部：建议任务 chips、多行输入框（`ComposerTextView`）、长按空格说话、暂停/继续、停止、发送。
  - **快捷键**：`回车` 直接发送；`Shift+回车` 换行；输入框聚焦时长按 `空格 ≥0.3s` 进入语音聆听（松开即识别并发送，轻点空格仍是普通空格）；拼音输入法组字中（hasMarkedText）不拦截回车/空格。
  - 状态栏：步数 / Token / 估算费用 / 本地优先提示。
- **小窗模式**（`⌘⇧M` 或顶部小窗按钮）：
  - 无边框、置顶、跨 Space 的悬浮面板（`MiniPanel`）。
  - 只保留状态点、单行输入框、发送、展开、关闭。
  - 回车直接提交；`Esc` 关闭；输入框自动聚焦。
- **语言**：
  - 默认中文（本机）；`语言` 菜单可切换 中文 / English。
  - 也支持环境变量 `SKYFREE_LANG=zh|en` 或 `AppleLanguages` 自动判断，方便 GitHub 开源分发。
  - 文案通过 `L10n.t("中文", "English")` 提供，后续可迁移到 `.strings` 资源。

## 构建与运行

```bash
cd apps/macos
swift build
.build/debug/SkyFree
```

打包：

```bash
./scripts/build_dmg.sh
open dist/SkyFree.app
# DMG: dist/SkyFree-0.1.0.dmg
```

## 与后端的关系

- 主窗口通过 `ThunderAgentCore.DaemonClient` 拉起 `thunder-agentd`（支持 `THUNDER_AGENTD_BIN`，打包版从 `.app/Contents/Resources/thunder-agentd` 加载）。
- 内置演示任务（计算 12×34 / 56×78）走真实 daemon 执行 + AX 验收。
- 任意任务在配置 `DEEPSEEK_API_KEY` 后调用 Python 侧车 `services.agent.cli`。
- 长按空格/按住说话按钮走 daemon 的 `voice_start` → `voice_partial` 事件（实时显示识别中文本）→ `voice_stop` 返回最终文本后自动 `submit()`；底层是 macOS Speech framework 端侧识别（`LiveSpeechRecognizer`）。

- 中间层：`services.agent.general_runner` 默认启用连续视频小模型预处理（`runtime/video_stream.py`）和并行子智能体团队（`services/agent/subagents.py`）。
- DeepSeek 余额不足/不可用时自动回退到本机 Ollama（优先 qwen3:4b，可用 `SKYFREE_OLLAMA_MODEL` 指定），全程离线也能跑。

## 已知限制

- 确认卡片目前为演示触发（输入含“发送/邮件”时出现），尚未与真实执行器逐动作绑定。
- 成本 HUD 为占位，真实 token/费用由侧车账本产生。
- 未做正式 Developer ID 签名与公证（当前 adhoc 签名）。
