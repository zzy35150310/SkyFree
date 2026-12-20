# 语音交互骨架（Voice Pipeline）

低延迟中文语音交互的 Python 侧骨架，位于 `services/agent/voice/`。核心设计原则：

- **可测试**：`FakeASR` / `FakeTTS` / `EnergyVAD` 纯 Python，无麦克风即可覆盖状态机、端点、打断与句切分。
- **可插拔**：ASR / TTS / VAD / KWS 均以适配器接口隔离，真实后端懒加载可选依赖。
- **状态清晰**：`idle → listening → thinking → speaking → listening`，支持 barge-in 打断。

## 端到端管线

```mermaid
flowchart LR
    MIC[麦克风 PCM 16kHz] --> AEC[AEC / 半双工闸门]
    AEC --> VAD[VAD<br/>Energy / Silero / sherpa-onnx]
    VAD -->|speech_start| GATE{状态机}
    VAD -->|speech_end 300-500ms| ASR[ASR<br/>Apple Speech / sherpa-onnx / SenseVoice]
    ASR --> KWS[KWS 文本匹配<br/>SkyFree/小飞/停/暂停]
    KWS -->|wake| CMD[命令文本]
    KWS -->|interrupt| BARGE[barge-in 取消 TTS]
    CMD --> LLM[on_command 回调]
    LLM --> SPLIT[按句切分<br/>split_sentences]
    SPLIT --> TTS[TTS 流式<br/>AVSpeech / CosyVoice / Kokoro]
    TTS --> SPK[扬声器]
    SPK -.播放中.-> GATE
    GATE -.speaking 中检测到语音/停.-> BARGE
    BARGE --> GATE
```

状态机：

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> listening: start()
    listening --> thinking: 命令文本
    thinking --> speaking: on_command 返回文本
    speaking --> listening: 播报完成
    speaking --> listening: barge-in（VAD speech_start / 停 / 暂停 / PTT）
    thinking --> listening: barge-in
    listening --> idle: stop()
    speaking --> idle: stop()
```

输入模式：

- **PTT**（`InputMode.PTT`）：`push_to_talk_start()` 录音，`push_to_talk_end()` 转写并执行，不要求唤醒词。
- **唤醒词**（`InputMode.WAKE_WORD`）：文本级匹配 `SkyFree` / `小飞`，剥离唤醒词后的剩余文本作为命令；仅唤醒词无命令时保持聆听。
- **VAD 端点**（`InputMode.VAD`，可叠加 `require_wake_word`）：`EnergyVAD` 默认静音 400ms 判定句尾，可配置 300–500ms。

## 选型对比

### ASR

| 方案 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- |
| Apple SpeechAnalyzer / Speech | macOS 原生、零额外下载、系统级低延迟与隐私（端侧） | 需 macOS 26+；Python 需 Swift/PyObjC 桥接；中文热词定制弱 | macOS 优先发布、端侧默认 |
| sherpa-onnx（流式 Zipformer / Paraformer） | 全平台端侧、C++ 推理快、支持流式 partial、离线可用 | 需分发模型（几十~百 MB）；中文模型需自行选型 | 跨平台端侧主选 |
| SenseVoice（FunAudioLLM） | 中文识别强、自带语种/情感/事件标记、非自回归推理快 | 模型较大、偏离线批处理、流式支持需 ONNX 导出 | 端侧高准确率、可接受稍高延迟 |
| whisper.cpp | 生态成熟、多语种、量化后体积可控 | 非流式、中文短句延迟偏高、需要 VAD 切段 | 离线兜底、多语种场景 |

建议：macOS 走 Apple SpeechAnalyzer；跨平台/可定制走 sherpa-onnx 流式；离线高精度回退 SenseVoice / whisper.cpp。接口见 `voice/asr.py`。

### TTS

| 方案 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- |
| AVSpeechSynthesizer（`say` CLI 可选） | macOS 系统自带、零延迟启动、离线隐私 | 音色机械、仅 macOS | MVP / 兜底 |
| CosyVoice | 中文自然度高、支持音色克隆与流式 | 云端有网络与隐私成本；本地需 GPU | 云端高质量 / 本地 GPU |
| Kokoro | 轻量端侧、多语种、ONNX 可跑 | 中文音色与韵律弱于 CosyVoice | 端侧轻量默认 |
| 云端 TTS（Azure / 火山 / 阿里等） | 音质稳定、SSML 控制丰富 | 需联网、按量计费、语音出域需合规评估 | 联网场景高质量 |

骨架提供 `split_sentences` / `SentenceChunker`，LLM 流式输出可按句立即送 TTS，首句即播。接口见 `voice/tts.py`。

### KWS

文本级 `KeywordMatcher` 零依赖，适合 ASR 后的命令解析；低功耗常驻监听可用 sherpa-onnx KWS（关键词 + boosting）或系统级唤醒词，接口见 `voice/kws.py`。

## AEC 与半双工兜底

- **目标**：`speaking` 状态下持续采集麦克风以支持 barge-in，同时避免 TTS 回声误触发 VAD/ASR。
- **首选（全双工）**：系统 AEC（macOS VoiceProcessingIO / WebRTC AEC3）+ 参考信号（播放 PCM）对齐；VAD 仅在 AEC 残差上运行，可配置更高能量阈值。
- **兜底（半双工）**：无法获得参考信号或 AEC 效果差时，`speaking` 期间关闭 VAD 音频输入，仅接受显式打断（PTT 按下、`停`/`暂停` 文本、UI 按钮）；或在播放时静音麦克风。`VoicePipeline(barge_in=False)` 即为此模式。
- **折中**：播放期间启用较高阈值 VAD，仅近讲高能量语音可打断，减少自激。

## 延迟预算（端侧目标 < 800ms 首声）

| 阶段 | 预算 | 说明 |
| --- | --- | --- |
| 端点静音 | 300–500ms | 可配置；越低越快但易截断 |
| ASR 尾包解码 | 80–200ms | 流式模型 partial 可提前准备 |
| 命令/LLM 首 token | 150–400ms | 可先用填充语“好的”降低感知延迟 |
| 首句切分 | <10ms | 标点即切，`SentenceChunker` |
| TTS 首包 | 80–250ms | 端侧 AVSpeech/Kokoro 更快，云端需预连接 |
| 播放启动 | 20–50ms | 缓冲 1–2 帧即可起播 |

优化：ASR partial 预判命令、LLM 流式按句切分、TTS 预建连接与预热模型、VAD 端点 300–400ms 起步实测调整。

## PIPL 语音隐私

- **最小必要**：仅在用户主动触发（PTT / 唤醒词）后采集；默认不上传原始音频。
- **端侧优先**：VAD/ASR/TTS 尽量端侧（Apple Speech / sherpa-onnx / Kokoro / AVSpeech），原始音频不出设备。
- **单独同意与告知**：使用云端 ASR/TTS（如 CosyVoice）时需明示处理目的、接收方、留存期限，取得单独同意；提供关闭语音功能开关。
- **不落盘/短留存**：音频缓冲仅驻留内存，句尾即清；调试日志默认不保存音频与完整转写，必要时脱敏并限期删除。
- **可撤回与删除**：提供语音记录查看/删除入口；唤醒词检测在本地完成，避免常驻上传。
- **跨境与委托处理**：云端服务若涉及境外传输需做合规评估并签署数据处理协议；默认选择境内节点。
- **权限提示**：macOS 麦克风/语音识别权限按需申请，首次使用说明用途。
