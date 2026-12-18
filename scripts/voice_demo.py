#!/usr/bin/env python3
"""Thunder Agent 真实语音后端演示。

默认流程：
1. 用本机 ``say``（优先 Tingting 中文语音）播报一句中文；
2. 若 ``thunder-voice`` 已构建且语音识别/麦克风权限已授权，录音 3 秒并打印识别文本；
3. 否则打印中文权限引导（含系统设置 open 命令），并退化到文本模式验证 VoicePipeline。

用法：
    uv run python scripts/voice_demo.py
    uv run python scripts/voice_demo.py --text "你好，我是雷霆助手。" --seconds 3
    uv run python scripts/voice_demo.py --file /path/to/audio.wav
    uv run python scripts/voice_demo.py --no-tts --text-only "打开设置"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.voice import (  # noqa: E402
    AppleSpeechASR,
    AVSpeechTTS,
    FakeASR,
    FakeTTS,
    InputMode,
    VoicePipeline,
    VoiceState,
)
from services.agent.voice.asr import PERMISSION_GUIDANCE, find_voice_helper  # noqa: E402
from services.agent.voice.tts import split_sentences  # noqa: E402


def _print_permission_guidance(status: dict) -> None:
    speech = status.get("speech", "unknown")
    mic = status.get("microphone", "unknown")
    print(f"[权限] 语音识别={speech}，麦克风={mic}")
    if speech != "granted":
        print(f"[引导] 语音识别未授权：{PERMISSION_GUIDANCE['speech']}")
        print("       或在“系统设置 → 隐私与安全性 → 语音识别”中勾选终端/Thunder。")
    if mic != "granted":
        print(f"[引导] 麦克风未授权：{PERMISSION_GUIDANCE['microphone']}")
        print("       或在“系统设置 → 隐私与安全性 → 麦克风”中勾选终端/Thunder。")


def _tts_demo(text: str, no_tts: bool) -> bool:
    tts = AVSpeechTTS()
    if not tts.available():
        print("[TTS] 未找到 macOS `say` 命令，跳过真实播报。")
        return False
    voice = tts.resolve_voice()
    print(f"[TTS] 音色={voice or '系统默认'}，按句播报：{split_sentences(text)}")
    if no_tts:
        print("[TTS] --no-tts 已指定，跳过实际播报。")
        return True
    try:
        asyncio.run(tts.speak(text))
    except Exception as exc:  # noqa: BLE001
        print(f"[TTS] 播报失败：{exc}")
        return False
    print("[TTS] 播报完成。")
    return True


def _helper_status(helper: str) -> dict:
    try:
        proc = subprocess.run(
            [helper, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"[ASR] 读取权限状态失败：{exc}")
    return {}


async def _text_mode(transcript: str) -> None:
    """Fallback: drive the real VoicePipeline state machine with text input."""
    replies: list[str] = []

    async def on_command(text: str) -> str:
        replies.append(text)
        return f"已收到指令：{text}。"

    pipeline = VoicePipeline(
        on_command,
        asr=FakeASR([transcript]),
        tts=FakeTTS(),
        mode=InputMode.PTT,
    )
    await pipeline.start()
    await pipeline.push_to_talk_start()
    await pipeline.feed_audio([0.2] * 160)
    await pipeline.push_to_talk_end()
    await pipeline.wait_for_state(VoiceState.LISTENING, timeout=3.0)
    print(f"[文本模式] 输入：{transcript}")
    print(f"[文本模式] 命令回调：{replies}")
    print(f"[文本模式] 最终状态：{pipeline.state.value}")
    await pipeline.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Thunder Agent 真实语音后端演示")
    parser.add_argument("--text", default="你好，我是雷霆助手，正在使用本地语音合成播报。", help="TTS 播报文本")
    parser.add_argument("--seconds", type=float, default=3.0, help="麦克风录音秒数")
    parser.add_argument("--locale", default="zh-CN", help="识别语言")
    parser.add_argument("--file", default=None, help="直接识别指定音频文件（WAV/AIFF 等）")
    parser.add_argument("--helper", default=None, help="thunder-voice 可执行文件路径")
    parser.add_argument("--no-tts", action="store_true", help="跳过 TTS 播报")
    parser.add_argument("--text-only", default=None, help="直接以文本模式验证管线（跳过麦克风）")
    args = parser.parse_args(argv)

    print("=== Thunder 本地语音演示 ===")
    tts_ok = _tts_demo(args.text, args.no_tts)

    if args.text_only is not None:
        asyncio.run(_text_mode(args.text_only))
        return 0

    helper = find_voice_helper(args.helper)
    if not helper:
        print("[ASR] 未找到 thunder-voice 辅助程序。")
        print("       请先在 native/ 目录执行：cd native && swift build")
        print("[退化] 进入文本模式验证 VoicePipeline ...")
        asyncio.run(_text_mode("打开设置"))
        return 0

    asr = AppleSpeechASR(helper_path=helper, locale=args.locale)
    print(f"[ASR] 使用辅助程序：{helper}")

    if args.file:
        try:
            text = asr.transcribe_file(args.file)
            print(f"[ASR/文件] 识别结果：{text or '（空）'}")
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"[ASR/文件] 失败：{exc}")
            print("[退化] 进入文本模式验证 VoicePipeline ...")
            asyncio.run(_text_mode("打开设置"))
            return 0

    status = _helper_status(helper)
    if status.get("speech") != "granted" or status.get("microphone") != "granted":
        _print_permission_guidance(status)
        print("[退化] 权限未就绪，进入文本模式验证 VoicePipeline ...")
        asyncio.run(_text_mode("打开设置"))
        return 0

    print(f"[ASR] 开始录音 {args.seconds:g} 秒，请说话 ...")
    try:
        text = asr.listen(args.seconds)
    except Exception as exc:  # noqa: BLE001
        print(f"[ASR] 录音识别失败：{exc}")
        print("[退化] 进入文本模式验证 VoicePipeline ...")
        asyncio.run(_text_mode("打开设置"))
        return 0
    print(f"[ASR] 识别结果：{text or '（未识别到语音）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
