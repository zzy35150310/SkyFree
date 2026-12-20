# 真实语音后端（macOS 本地 ASR / TTS）

面向 macOS 26 / Apple Silicon 的本地、离线优先中文语音实现。所有能力均不依赖云端服务，中国大陆网络环境下可直接使用。

## 1. 选型

### TTS：`AVSpeechTTS`（系统 `say` CLI）

- 实现文件：`services/agent/voice/tts.py`
- 调用 macOS 自带 `say`（底层为 AVSpeechSynthesizer），零额外依赖、离线可用。
- 默认优先选择系统中文普通话音色 `Tingting`（zh_CN），可用 `voice=` 覆盖；`rate=` 对应 `say -r`。
- 流式按句：`stream(text)` 内部使用 `split_sentences` 切句，逐句启动 `say` 并在每句后 `yield`，管线可在句间取消（barge-in 打断会 kill 子进程）。
- 支持 `output_path` / `synthesize_to_file()` 输出 WAVE 文件（`say -o ... --file-format=WAVE`），用于测试或文件模式。
- 若系统无 `say`，`available()` 返回 `False`，`stream` 抛出明确 `RuntimeError`。

### ASR：`AppleSpeechASR` + Swift 辅助程序 `thunder-voice`

- Swift 实现：`native/Sources/ThunderCore/Voice.swift`（`Speech` + `AVFoundation`）
  - `SpeechFileTranscriber`：`SFSpeechRecognizer` + `SFSpeechURLRecognitionRequest`，识别 WAV/AIFF 等音频文件；
  - `LiveSpeechRecognizer`：`AVAudioEngine` 麦克风采集 + `SFSpeechAudioBufferRecognitionRequest`，实时 partial/final；
  - 在设备支持时优先 `requiresOnDeviceRecognition = true`（端侧离线识别）。
- 独立可执行：`native/Sources/thunder-voice/main.swift`（SwiftPM 产品 `thunder-voice`）
  - `thunder-voice status [--json]`：查询语音识别 / 麦克风权限与引导命令；
  - `thunder-voice transcribe --file <path> [--locale zh-CN] [--json]`：文件识别；
  - `thunder-voice listen [--seconds 3] [--locale zh-CN] [--json]`：麦克风录音识别。
  - `Info.plist` 内嵌 `NSSpeechRecognitionUsageDescription` 与 `NSMicrophoneUsageDescription`（`-sectcreate __TEXT __info_plist`）。
- Daemon JSONL 路由（`native/Sources/ThunderCore/Daemon.swift`）：
  - `voice_permissions`（`{"request": true}` 可触发系统授权弹窗）
  - `voice_transcribe`（`{"file": "..."}`）
  - `voice_start`（开始麦克风监听，异步推送事件 `voice_partial` / `voice_final`）
  - `voice_stop`（结束监听并返回 `{"text": "..."}`）
- Python 适配器：`AppleSpeechASR`（`services/agent/voice/asr.py`）
  - `transcribe(audio, sample_rate)`：将 PCM 写成 16kHz 单声道 16-bit WAV，调用 `thunder-voice transcribe --json`；
  - `transcribe_file(path)`、`listen(seconds)`、`status()`；
  - 辅助程序查找顺序：`helper_path` → `$THUNDER_VOICE_BIN` → `PATH` → `native/.build/{debug,release}/thunder-voice`。
  - 懒加载：构造适配器不触发子进程/权限请求；缺失辅助程序时抛出中文 `ASRError`。

### 管线集成

`services/agent/voice/pipeline.py` 新增 `build_real_pipeline()`：

```python
from services.agent.voice import build_real_pipeline

pipeline = build_real_pipeline(on_command, locale="zh-CN")
# 也可显式注入任意 ASRAdapter / TTSAdapter（测试注入 Fake 或自定义实现）
pipeline = build_real_pipeline(on_command, asr=my_asr, tts=my_tts)
```

- 默认使用 `AppleSpeechASR` + `AVSpeechTTS`；
- `fallback_to_fake=True`（默认）时，辅助程序未构建或 `say` 不可用会退化到 `FakeASR`/`FakeTTS`，保证文本/PTT 流程仍可运行；
- PTT（`push_to_talk_*`）、唤醒词（`SkyFree`/`小飞`）、VAD 端点、打断（`停`/`暂停`/语音 barge-in）行为保持不变。

## 2. 权限（macOS TCC）

首次使用麦克风 / 语音识别需授权；命令行工具通常归属于启动它的终端 App：

- 语音识别：`系统设置 → 隐私与安全性 → 语音识别`
  ```bash
  open "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition"
  ```
- 麦克风：`系统设置 → 隐私与安全性 → 麦克风`
  ```bash
  open "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
  ```

权限未授权时，`thunder-voice` 输出 `code=permission_denied` 的 JSON，Python 侧 `ASRError` 与 `scripts/voice_demo.py` 会打印上述中文引导与 `open` 命令。

## 3. 构建与验证

```bash
# 构建 Swift 包（ThunderCore / thunder-agentd / thunder-voice）
cd native && swift build

# 离线测试（fake 适配器、命令存在性、状态机、helper 协议、daemon 路由）
uv run pytest services/agent/tests/test_voice.py services/agent/tests/test_voice_real.py

# 演示：TTS 播报 + 权限就绪时录音 3 秒识别，否则打印引导并退化文本模式
uv run python scripts/voice_demo.py
uv run python scripts/voice_demo.py --no-tts --text-only "打开设置"
uv run python scripts/voice_demo.py --file /path/to/audio.wav

# 可选真实端到端测试（需已授权语音识别）
THUNDER_VOICE_REAL=1 uv run pytest services/agent/tests/test_voice_real.py -k real
```

## 4. 延迟预算（端侧）

| 阶段 | 实测/预期 | 说明 |
| --- | --- | --- |
| 端点静音 | 300–500ms | `EnergyVAD` 可配置；`VADConfig(silence_ms=...)` |
| 文件/短音频 ASR | 0.3–1.5s | `SFSpeechURLRecognitionRequest` 一次性返回；取决于音频长度与端侧模型 |
| 麦克风 ASR | 首 partial ~0.3–0.8s | `shouldReportPartialResults=true`，`voice_partial` 事件可提前展示 |
| TTS 首声启动 | ~100–300ms | `say` 子进程冷启动；系统已缓存音色时更快 |
| 按句切分 | <10ms | `split_sentences` 标点即切 |
| 句间打断 | 立即 | `CancelledError` 时 kill 当前 `say` 子进程，剩余句子不再播报 |

## 5. 已知限制

- **系统绑定**：仅 macOS；依赖系统 `say` 与 Speech framework。macOS 26 上 Speech 框架部分语言/设备可能仍走在线识别（`supportsOnDeviceRecognition` 为 false 时），可在 `Voice.swift` 中强制 `requiresOnDeviceRecognition = true` 以禁用联网。
- **权限归属**：命令行 `thunder-voice` 的 TCC 权限归属于父终端；打包成 `.app` 后需为应用单独授权。`Info.plist` 已内嵌 usage description，但直接在终端运行时仍由终端 App 的 plist 决定。
- **热词/领域词**：系统 Speech 不支持自定义热词；识别命令词（如“SkyFree”）准确率有限，后续可切换 sherpa-onnx/SenseVoice（接口已预留）。
- **`say` 音色**：Tingting 音色机械感较强；`say` 播报延迟为阻塞式逐句，不支持音频帧级流式回调。需要更低延迟/自然音色可接入 Kokoro/CosyVoice。
- **回声与全双工**：当前 barge-in 依赖 VAD 能量阈值，外放 TTS 可能自激；生产环境建议耳机或启用半双工（`barge_in=False` / 播放时静音麦克风）或接入 AEC。
- **`say -o` 输出格式**：`synthesize_to_file` 固定 16kHz LEI16 WAVE；`stream(output_path=...)` 默认 22050Hz，仅用于调试。
- **daemon 阻塞**：`voice_transcribe` 与 `voice_permissions` 在 daemon 读循环线程同步执行，长音频识别会阻塞后续请求；生产可改为异步任务 + 事件。
