# SkyFree

开源的 macOS 桌面智能体，对标 OpenAI Skydive：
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

## 接入「一切皆可反代」（本地 OpenAI 兼容接口）

SkyFree 主窗口「模型与 API 设置」里新增回答模型选择：`自动` / `一切皆可反代（本机 9411）` / `DeepSeek` / `本地 Ollama`。
默认 `auto` 顺序为 DeepSeek → 反代 → Ollama → 兜底回复。

1. 启动反代：`cd ~/Desktop/一切皆可反代 && ./start.sh`，确认 `curl -sS http://127.0.0.1:9411/health` 返回 `ok:true`。
2. 确认目标桌面应用带调试端口运行，例如豆包工作 `--remote-debugging-port=9333`（`./restart-app.sh doubao-work`，会重启应用）。
3. SkyFree 设置里选择「一切皆可反代（本机 9411）」并点「测试反代」。
4. 命令行测试：`SKYFREE_CHAT_PROVIDER=local_proxy .venv/bin/python -m services.agent.chat --message "你好" --no-history --json`

地址、Key、模型默认读取 `~/Desktop/一切皆可反代/config.json`（`host`/`port`/`api_key`，模型默认 `doubao-work`），可用
`SKYFREE_PROXY_BASE_URL`、`SKYFREE_PROXY_API_KEY`、`SKYFREE_PROXY_MODEL` 覆盖。反代通过 DOM 转发最后一条 user 消息，回答通常 30–90 秒，适合聊天；桌面规划器目前仍以 DeepSeek 为主。

## 当前状态
- FIM v2：610K 参数（残差+SE+显式运动差分），合成+真实截图背景混合训练；纯合成 val joint 1.000、全真实背景困难集 joint 0.998（旧版 0.798）；ONNX CPU 1.57ms/帧；运行时默认**按需推理**（不常驻、无后台线程，只在观察时有变化才裁一小片 128×128 跑一次，见 `docs/fim.md`）
- 原生 daemon：`cd native && swift build`（ScreenCaptureKit / AX / CGEvent / 热键）
- 菜单栏 App：`cd apps/macos && swift build`
- 训练：`cd training && uv sync --extra dev && uv run pytest`（83 tests；FIM Predictor 阶段三/四/五/六/七、最终审查、修复阶段 1/2、容量阶梯与新架构候选见 `docs/FIM-Predictor-1.0-阶段3-数据采集与自动标注报告.md`、`docs/FIM-Predictor-1.0-阶段4-模型设计.md`、`docs/FIM-Predictor-1.0-阶段5-训练与优化报告.md`、`docs/FIM-Predictor-1.0-阶段6-真实世界测试报告.md`、`docs/FIM-Predictor-1.0-阶段7-接入SkyFree报告.md`、`docs/FIM-Predictor-1.0-最终审查报告.md`、`docs/FIM-Predictor-1.0-修复阶段1-时序数据与泄漏修复.md`、`docs/FIM-Predictor-1.0-修复阶段2-时间头运动特征修复.md`、`docs/FIM-Predictor-1.1-容量阶梯-100K-250K-500K.md`、`docs/FIM-Predictor-1.1-新架构候选.md`）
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
- **FIM Predictor 1.0 已接入（阶段七）**：`runtime/fim_predictor_v1.py`（v1 结构化 GRU，ONNX Runtime 优先、PyTorch 回退，懒加载/失败降级/可关闭）+ `runtime/fim_runtime_api.py`（统一 payload `skyfree.fim.unified.v1`，影子模式、预测无执行权限、动作键剥离、PolicyEngine 审核不变）+ `ShadowComparisonTracker`（预测 vs 1 秒后 weak_label 差异 JSONL，只追加不覆盖）；`runtime/fim_predictor_runtime.py` 旧 proto 仍保留兼容；`general_runner` 默认 v1，支持 `--predictor-backend {auto,onnx,torch,off}`/`--predictor-onnx`/`--predictor-shadow-log`/`--no-predictor`；MCP `fim_predict` 工具切到 v1 并返回 shadow/safety 字段，见 `docs/FIM-Predictor-1.0-阶段7-接入SkyFree报告.md`
- **FIM Predictor 1.0 阶段四/五**：选定 56,341 参数结构化 GRU（`training/predictor/model_v1.py`、`train_v1.py`），在 `predictor_mix_en` **synthetic** 数据上完成 8 轮 CPU 训练、Persistence 对比、ONNX 导出（238,391 字节，CPU 单线程 median 0.8962ms）与断点续训测试；指标仅代表 synthetic baseline，不是真实准确率
- **FIM Predictor 1.0 阶段六**：新增 `training/predictor/benchmark_v1.py` 真实评测系统（按 `human`/`weak_label` 分组、分应用、每类误报率、混淆矩阵、预测提前量、延迟/12s 资源采样、错误样本报告）；当前仅 1 条真实弱标注样本（`status=insufficient_real_samples`），synthetic 模型在真实静态样本上出现高置信度误报（confidence 0.959、ECE 0.944），不能当真实准确率；屏幕不可共享导致新 Session 采集失败，待复录
- **FIM Predictor 1.0 阶段七接入**：`runtime/fim_predictor_v1.py` 支持 ONNX Runtime（主 `.venv` 已装 onnxruntime 1.32.0）与 PyTorch 双后端，正式 v1 产物合成测试帧上 Torch/ONNX 输出差 `0.0`，端到端 observe median Torch `0.9977ms` / ONNX `1.0525ms`；`FIMRuntime` 统一接口保持 FIM v2 与 Predictor 独立运行，Predictor 关闭/加载失败不影响 FIM v2；预测输出无执行权限且动作键会被剥离，`PolicyEngine` 安控不变；`ShadowComparisonTracker` 对比真实帧 weak_label 并追加 JSONL（不是人工标签，不能当真实准确率）；runtime+services tests `283 passed, 1 skipped`
- **FIM Predictor 1.0 修复阶段 1（时序数据 + 去 AX 泄漏，仍 NO-GO）**：新增真实时序合成 v2 数据生成器（8 帧运动历史、零 AX、Session/背景隔离、dHash 去重）、只读修复审计与 4 项测试，重训 56K 基线；8 帧全相同比例从 1.0 降到 0.0，新模型 synthetic val `joint_acc 0.290 vs 0.060`，时间头仍差于常数、OOD 置信度仍虚高；详见 `docs/FIM-Predictor-1.0-修复阶段1-时序数据与泄漏修复.md`。
- **FIM Predictor 1.0 修复阶段 2（时间头运动特征，仍 NO-GO）**：新增 58,405 参数 `fim_predictor_1.0_structured_gru_motion`，46 维帧差运动特征直接进入 96→1 时间头；synthetic val `joint_acc 0.410`、changed `time_mae 0.163053`（首次优于固定常数 `0.251136`），但 ECE joint 升至 0.251454、空白/真实弱标注仍高置信误报，真实标注仍为 0、影子内存未限、新 checkpoint 未替换运行时默认；详见 `docs/FIM-Predictor-1.0-修复阶段2-时间头运动特征修复.md`。
- **FIM Predictor 1.1 250K 接入运行时（2026-12-25，仍保持影子模式）**：默认 checkpoint 从旧本地 `v1_phase5_en` 切到仓库内开源 `models/fim-predictor-1.1/fim-predictor-1.1-250k.{pt,onnx}`；运行时架构白名单新增 motion 架构，移动端 `/api/health` 返回 `model=fim-predictor-1.1-250k`、`tier=250k`、`shadow_mode=true`、`predictor_may_execute=false`；运行时+移动端测试 `15 passed`，默认 ONNX/Torch 实测均成功；仍是 synthetic-only、真实人工标注 0，详见 `docs/FIM-Predictor-1.1-250K运行时接入.md`。
- **FIM Predictor 1.1 容量阶梯（100K/250K/500K，仍 NO-GO）**：新增 `motion_100k`（101,901 参数）、`motion_250k`（251,453 参数）、`motion_500k`（498,517 参数）三档运动特征模型预设、单测与 10 轮 synthetic 筛选；同配置 10 轮 `joint_acc` 分别为 58K `0.175` / 100K `0.175` / 250K `0.265` / 500K `0.321`，500K ONNX `2,052,370` 字节、CPU 中位延迟 `2.79ms`；真实人工标注仍为 0，详见 `docs/FIM-Predictor-1.1-容量阶梯-100K-250K-500K.md`。
- **FIM Predictor 1.1 模型矩阵与开源权重**：当前首选为 **250K**（`motion_250k`，251,453 参数）；四档按参数量命名为 `58K / 100K / 250K / 500K`，对应 `build_predictor("58k" | "100k" | "250k" | "500k")`，不使用 Pro/Ultra 品牌档位；合成预览权重与模型卡位于 `models/fim-predictor-1.1/`，明确标注 synthetic-only、非生产级、保持影子模式。
- **FIM Predictor 1.0 最终审查（NO-GO，保持影子模式）**：新增 `training/predictor/final_audit.py` 审计脚本与 6 项测试，复核发现 synthetic 训练输入 `ax` 来自变化后的 `after_ax`（标签泄漏：4 项 AX 特征对标签规则准确率 1.0），而运行时/评测传全零 AX——同一 checkpoint 验证集 joint acc 从 `0.968` 跌到 `0.190`、ECE 从 `0.0356` 升到 `0.6476`、平均置信度仍 `0.838`；历史帧 100% 为 8 帧相同静态图；真实样本/空白/噪声均被高置信度误报 `disappear/dialog/dismiss`（conf 0.96~0.97，uncertainty_flag=false）；`ShadowComparisonTracker.records` 无上限（约 2.86KB/条，2fps 24h 预计 494MB）；ONNX/PyTorch 一致性通过（500/500，最大差 3.8e-6）。结论：当前 checkpoint 不可作为真实世界预测发布，需先移除 AX 泄漏/重生成时序数据/校准置信度/限制影子记录后再评；详见 `docs/FIM-Predictor-1.0-最终审查报告.md`，训练侧 `69 passed`
- 大模型多子智能体：`services/agent/subagents.py` 默认并行派发 ax/vision/motion/risk 四个侦察子智能体，Lead 可 `spawn` 追加临时子智能体，`docs/subagents.md`
- 本地回退：DeepSeek 余额不足/401/网络不通时自动切换到本机 Ollama（优先 `qwen3:0.6b`，`SKYFREE_OLLAMA_MODEL` 可覆盖），全程离线可用

## 安卓助手（PWA + Capacitor APK 0.1.0，2026-12-25）

- `python scripts/android_assistant.py --offline` 启动本地移动端助手（默认 `127.0.0.1:8765`）
- 手机同一 Wi-Fi 访问：`python scripts/android_assistant.py --host 0.0.0.0`，用安卓 Chrome 打开 Mac 局域网 IP，菜单“添加到主屏幕”即可像 App 一样使用
- **可安装 APK**：`dist/SkyFree-Android-0.1.0-debug.apk`（包名 `com.skyfree.assistant`，4.1 MB，复用同一套 `services/mobile/web/` 页面，Capacitor 封装）；首次打开填 Mac 局域网服务地址，顶部显示 `250K 在线` 即可聊天
- 前端：`services/mobile/web/`（响应式 UI + PWA manifest + Service Worker）；后端：`services/mobile/server.py`（`/api/health`、`/api/chat`，复用 `services.agent.chat` 的 DeepSeek/Ollama/离线回退）
- 构建/使用说明见 `apps/android/README.md`，接口与实测记录见 `docs/android-assistant.md`

## 新增能力（2026-12-20）
- **AI 助手模式**：非桌面指令（闲聊、问答、写作）走 `services/agent/chat.py`，DeepSeek 回答并保留最近对话；桌面/视频指令才进入操控循环
- **视频剪辑技能**：`services/agent/skills/video_edit.py`（ffmpeg/ffprobe）支持裁剪、拼接、提取音频、转 GIF、压缩、缩放、加字幕、截帧、变速；自然语言如“把桌面最新视频剪成前 5 秒”
- **虚拟光标**：豆包模拟鼠标同款三圆角蓝白纸飞机光标；20 点贝塞尔弧线 + smoothstep 缓动（220–650ms，按距离自适应），不再直线瞬移；可用真实鼠标直接按住拖动虚拟光标；执行点击/拖拽/滚轮时**不再移动真实鼠标指针**（单击优先 AXPress，回退时隐藏指针并在结束后还原原位）

## 视频剪辑 Skill（2026-12-20）
- `skills/video-editor/SKILL.md`：技能清单，告诉模型什么时候触发、怎么拆步骤、有哪些操作
- `services/agent/skills/registry.py`：SKILL.md 发现/匹配
- `services/agent/skills/video_pipeline.py`：DeepSeek 多步规划（trim→compress→gif 链式） + 规则兜底
- `services/agent/skills/video_extra.py`：crop / rotate / flip / mute / add_music / volume
- MCP 新增工具：`video_info`、`video_edit`
- 文档：`docs/video-skill.md`
