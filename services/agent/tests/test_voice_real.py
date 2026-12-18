"""Tests for the real local voice backends (offline by default).

Real microphone/Speech tests are opt-in via ``THUNDER_VOICE_REAL=1``.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from services.agent.voice import (
    AppleSpeechASR,
    AVSpeechTTS,
    FakeASR,
    FakeTTS,
    InputMode,
    VoicePipeline,
    VoiceState,
    build_real_pipeline,
)
from services.agent.voice import asr as asr_module
from services.agent.voice import tts as tts_module
from services.agent.voice.asr import (
    ASRError,
    PERMISSION_GUIDANCE,
    find_voice_helper,
    write_wav,
)

ROOT = Path(__file__).resolve().parents[3]
REAL_ENABLED = os.environ.get("THUNDER_VOICE_REAL") == "1"


def run(coro):
    return asyncio.run(coro)


async def wait_done(pipeline: VoicePipeline, timeout: float = 2.0) -> bool:
    for _ in range(int(timeout / 0.005)):
        if not pipeline.is_busy:
            return True
        await asyncio.sleep(0.005)
    return False


def _make_fake_helper(tmp_path: Path, body: str) -> Path:
    helper = tmp_path / "thunder-voice"
    helper.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    helper.chmod(helper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return helper


class _FakeProc:
    def __init__(self, returncode: int = 0, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._stderr = stderr
        self.killed = False

    async def communicate(self):
        return b"", self._stderr

    async def wait(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


# ---------------------------------------------------------------- TTS
def test_say_command_available_on_macos():
    if sys.platform != "darwin":
        pytest.skip("macOS only")
    assert shutil.which("say") is not None
    tts = AVSpeechTTS()
    assert tts.available() is True


def test_avspeech_tts_resolves_chinese_voice():
    if not shutil.which("say"):
        pytest.skip("say not available")
    voices = AVSpeechTTS.available_voices(refresh=True)
    assert voices
    tts = AVSpeechTTS()
    if "Tingting" in voices:
        assert tts.resolve_voice() == "Tingting"
    assert AVSpeechTTS(voice="Tingting").resolve_voice() == "Tingting"


def test_avspeech_tts_streams_by_sentence_with_mocked_say(monkeypatch):
    calls: list[list[str]] = []

    async def fake_exec(*cmd, **kwargs):
        calls.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(tts_module.asyncio, "create_subprocess_exec", fake_exec)
    tts = AVSpeechTTS(voice="Tingting", rate=190)
    chunks = run(_collect(tts.stream("你好。今天天气不错！要出门吗？")))
    assert len(chunks) == 3
    assert len(calls) == 3
    assert all(call[:5] == ["say", "-v", "Tingting", "-r", "190"] for call in calls)
    assert [call[-1] for call in calls] == ["你好。", "今天天气不错！", "要出门吗？"]
    assert tts.spoken == ["你好。", "今天天气不错！", "要出门吗？"]


async def _collect(agen):
    out = []
    async for chunk in agen:
        out.append(chunk)
    return out


def test_avspeech_tts_missing_say_raises(monkeypatch):
    monkeypatch.setattr(tts_module.shutil, "which", lambda name: None)
    tts = AVSpeechTTS()
    assert tts.available() is False
    with pytest.raises(RuntimeError):
        run(_collect(tts.stream("你好。")))


def test_avspeech_tts_nonzero_exit_reports_error(monkeypatch):
    async def fake_exec(*cmd, **kwargs):
        return _FakeProc(returncode=1, stderr=b"bad voice")

    monkeypatch.setattr(tts_module.asyncio, "create_subprocess_exec", fake_exec)
    tts = AVSpeechTTS(voice="Tingting")
    with pytest.raises(RuntimeError, match="bad voice"):
        run(_collect(tts.stream("你好。")))


def test_avspeech_tts_output_file(monkeypatch, tmp_path):
    seen = {}

    async def fake_exec(*cmd, **kwargs):
        seen["cmd"] = list(cmd)
        return _FakeProc()

    monkeypatch.setattr(tts_module.asyncio, "create_subprocess_exec", fake_exec)
    out = tmp_path / "out.wav"
    tts = AVSpeechTTS(voice="Tingting", output_path=str(out))
    run(_collect(tts.stream("测试。")))
    cmd = seen["cmd"]
    assert "-o" in cmd and cmd[cmd.index("-o") + 1] == str(out)
    assert "--file-format=WAVE" in cmd


# ---------------------------------------------------------------- ASR helper
def test_find_voice_helper_explicit_and_missing(tmp_path, monkeypatch):
    helper = _make_fake_helper(tmp_path, "print('{}')")
    assert find_voice_helper(str(helper)) == str(helper)
    monkeypatch.setenv("THUNDER_VOICE_BIN", str(helper))
    monkeypatch.setattr(asr_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(asr_module, "__file__", "/nonexistent/a/b/c/d/voice/asr.py")
    assert find_voice_helper() == str(helper)
    monkeypatch.delenv("THUNDER_VOICE_BIN")
    assert find_voice_helper() is None


def test_write_wav_format(tmp_path):
    import wave

    path = tmp_path / "a.wav"
    write_wav(path, [0.0, 0.5, -0.5], sample_rate=16000)
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 3


def test_apple_speech_asr_transcribe_invokes_helper(tmp_path):
    record = tmp_path / "args.json"
    helper = _make_fake_helper(
        tmp_path,
        f"""
import json, sys, wave
args = sys.argv[1:]
path = args[args.index("--file") + 1]
with wave.open(path, "rb") as wf:
    frames = wf.getnframes()
    rate = wf.getframerate()
with open({str(record)!r}, "w") as f:
    json.dump({{"args": args, "frames": frames, "rate": rate}}, f)
print(json.dumps({{"ok": True, "text": "打开设置", "locale": "zh-CN"}}))
""",
    )
    asr = AppleSpeechASR(helper_path=str(helper))
    assert asr.available() is True
    text = asr.transcribe([0.1] * 1600, sample_rate=16000)
    assert text == "打开设置"
    data = json.loads(record.read_text())
    assert data["args"][0] == "transcribe"
    assert data["args"][-1] == "--json"
    assert data["frames"] == 1600
    assert data["rate"] == 16000


def test_apple_speech_asr_empty_audio_returns_empty(tmp_path):
    helper = _make_fake_helper(tmp_path, "raise SystemExit('should not be called')")
    asr = AppleSpeechASR(helper_path=str(helper))
    assert asr.transcribe([], 16000) == ""


def test_apple_speech_asr_permission_denied_gives_chinese_guidance(tmp_path):
    helper = _make_fake_helper(
        tmp_path,
        """
import json, sys
print(json.dumps({
    "ok": False,
    "code": "permission_denied",
    "message": "语音识别权限未授权",
    "guidance": "请在系统设置中授权"
}))
sys.exit(2)
""",
    )
    asr = AppleSpeechASR(helper_path=str(helper))
    with pytest.raises(ASRError) as excinfo:
        asr.transcribe([0.1] * 1600, 16000)
    message = str(excinfo.value)
    assert "语音识别权限未授权" in message
    assert "引导" in message
    assert PERMISSION_GUIDANCE["speech"] in message


def test_apple_speech_asr_listen_calls_helper(tmp_path):
    record = tmp_path / "listen_args.json"
    helper = _make_fake_helper(
        tmp_path,
        f"""
import json, sys
args = sys.argv[1:]
with open({str(record)!r}, "w") as f:
    json.dump(args, f)
print(json.dumps({{"ok": True, "text": "帮我打开设置", "source": "microphone"}}))
""",
    )
    asr = AppleSpeechASR(helper_path=str(helper))
    assert asr.listen(3) == "帮我打开设置"
    args = json.loads(record.read_text())
    assert args[0] == "listen"
    assert args[args.index("--seconds") + 1] == "3"
    assert "--json" in args


def test_apple_speech_asr_missing_helper_raises(monkeypatch):
    monkeypatch.setattr(asr_module, "find_voice_helper", lambda explicit=None: None)
    asr = AppleSpeechASR()
    assert asr.available() is False
    with pytest.raises(ASRError, match="thunder-voice"):
        asr.transcribe([0.1] * 100, 16000)


# ---------------------------------------------------------------- pipeline integration
def test_build_real_pipeline_uses_injected_adapters():
    seen = []

    async def on_command(text):
        seen.append(text)
        return "好的。已完成。"

    tts = FakeTTS()
    asr = FakeASR(["打开设置"])
    p = build_real_pipeline(
        on_command,
        asr=asr,
        tts=tts,
        mode=InputMode.PTT,
    )
    assert isinstance(p, VoicePipeline)
    assert p.asr is asr
    assert p.tts is tts

    async def main():
        await p.start()
        await p.push_to_talk_start()
        await p.feed_audio([0.2] * 160)
        await p.push_to_talk_end()
        assert await wait_done(p)
        assert seen == ["打开设置"]
        assert tts.spoken == ["好的。", "已完成。"]
        assert p.state is VoiceState.LISTENING
        await p.stop()

    run(main())


def test_build_real_pipeline_falls_back_to_fake_when_unavailable(monkeypatch):
    monkeypatch.setattr(AppleSpeechASR, "available", lambda self: False)
    monkeypatch.setattr(AVSpeechTTS, "available", lambda self: False)
    p = build_real_pipeline(lambda text: "ok", fallback_to_fake=True)
    assert isinstance(p.asr, FakeASR)
    assert isinstance(p.tts, FakeTTS)


def test_build_real_pipeline_uses_real_adapters_when_available(monkeypatch):
    monkeypatch.setattr(AppleSpeechASR, "available", lambda self: True)
    monkeypatch.setattr(AVSpeechTTS, "available", lambda self: True)
    p = build_real_pipeline(lambda text: "ok", locale="zh-CN")
    assert isinstance(p.asr, AppleSpeechASR)
    assert isinstance(p.tts, AVSpeechTTS)
    assert p.asr.locale == "zh-CN"


def test_real_pipeline_wake_word_and_barge_in_with_injected_adapters():
    interrupted = []
    tts = FakeTTS(delay_s=0.2)

    p = build_real_pipeline(
        lambda text: "第一句。第二句。",
        on_interrupt=lambda: interrupted.append(True),
        asr=FakeASR(["小雷，打开设置"]),
        tts=tts,
        mode=InputMode.WAKE_WORD,
        barge_in=True,
    )

    async def main():
        await p.start()
        await p.handle_transcript("小雷，打开设置")
        assert await p.wait_for_state(VoiceState.SPEAKING)
        await asyncio.sleep(0.01)
        await p.handle_transcript("停")
        assert interrupted == [True]
        assert tts.cancelled == 1
        assert p.state is VoiceState.LISTENING
        await p.stop()

    run(main())


# ---------------------------------------------------------------- CLI / daemon (built artifacts)
def test_voice_helper_status_if_built():
    helper = find_voice_helper()
    if not helper:
        pytest.skip("thunder-voice not built (run `swift build` in native/)")
    proc = subprocess.run(
        [helper, "status", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["speech"] in {"granted", "denied", "not_determined", "restricted", "unknown"}
    assert payload["microphone"] in {"granted", "denied", "not_determined", "restricted", "unknown"}
    assert "Privacy_SpeechRecognition" in payload["speech_settings_command"]


def test_daemon_voice_routes_if_built(tmp_path):
    daemon_bin = ROOT / "native" / ".build" / "debug" / "thunder-agentd"
    if not daemon_bin.is_file():
        pytest.skip("thunder-agentd not built")
    missing = tmp_path / "missing.wav"
    requests = [
        {"id": "1", "type": "voice_permissions", "params": {}},
        {"id": "2", "type": "voice_transcribe", "params": {"file": str(missing)}},
        {"id": "3", "type": "voice_transcribe", "params": {}},
        {"id": "4", "type": "shutdown"},
    ]
    stdin = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [str(daemon_bin)],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {str(item.get("id")): item for item in lines if "id" in item}
    assert by_id["1"]["ok"] is True
    assert "speech" in by_id["1"]["result"]
    assert "microphone" in by_id["1"]["result"]
    assert by_id["2"]["ok"] is False
    assert by_id["2"]["error"]["code"] == "invalid_request"
    assert by_id["3"]["ok"] is False
    assert by_id["3"]["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------- optional real tests
@pytest.mark.skipif(not REAL_ENABLED, reason="set THUNDER_VOICE_REAL=1 to run real TTS/ASR")
def test_real_tts_and_file_asr_roundtrip(tmp_path):
    if not shutil.which("say"):
        pytest.skip("say unavailable")
    helper = find_voice_helper()
    if not helper:
        pytest.skip("thunder-voice not built")
    asr = AppleSpeechASR(helper_path=helper, locale="zh-CN")
    status = asr.status()
    if status.get("speech") != "granted":
        pytest.skip(f"speech permission not granted: {status}")

    wav_path = tmp_path / "tts.wav"
    tts = AVSpeechTTS()
    tts.synthesize_to_file("打开设置", str(wav_path))
    assert wav_path.stat().st_size > 1000
    text = asr.transcribe_file(str(wav_path))
    assert text
