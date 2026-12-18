"""ASR adapter interface with FakeASR and lazy optional backends."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Sequence


class ASRError(RuntimeError):
    pass


class ASRAdapter:
    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        raise NotImplementedError


class FakeASR(ASRAdapter):
    """Deterministic ASR for tests: pops queued transcripts and records audio."""

    def __init__(self, transcripts: Sequence[str] | None = None) -> None:
        self._queue: list[str] = list(transcripts or [])
        self.calls: list[list[float]] = []

    def enqueue(self, text: str) -> None:
        self._queue.append(text)

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        self.calls.append(list(audio))
        if self._queue:
            return self._queue.pop(0)
        return ""


PERMISSION_GUIDANCE = {
    "speech": (
        'open "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition"'
    ),
    "microphone": (
        'open "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"'
    ),
}


def find_voice_helper(explicit: str | None = None) -> str | None:
    """Locate the ``thunder-voice`` Swift helper binary.

    Order: explicit path -> ``$THUNDER_VOICE_BIN`` -> PATH -> native SwiftPM
    build directories relative to the repository root.
    """
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_bin = os.environ.get("THUNDER_VOICE_BIN")
    if env_bin:
        candidates.append(env_bin)
    in_path = shutil.which("thunder-voice")
    if in_path:
        candidates.append(in_path)
    root = Path(__file__).resolve().parents[3]
    candidates += [
        str(root / "native" / ".build" / "debug" / "thunder-voice"),
        str(root / "native" / ".build" / "release" / "thunder-voice"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def write_wav(path: str | Path, audio: Sequence[float], sample_rate: int = 16000) -> str:
    """Write mono 16-bit PCM WAV from float samples in [-1, 1]."""
    import wave

    path = str(path)
    frames = bytearray()
    for sample in audio:
        clamped = max(-1.0, min(1.0, float(sample)))
        frames += int(clamped * 32767).to_bytes(2, "little", signed=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(bytes(frames))
    return path


class AppleSpeechASR(ASRAdapter):
    """Real local ASR via the Swift ``thunder-voice`` helper (Speech framework).

    Two modes:
    - ``transcribe(audio, sample_rate)``: writes the PCM buffer to a temporary
      WAV and calls ``thunder-voice transcribe --file ... --json``.
    - ``listen(seconds)``: records from the microphone with
      ``thunder-voice listen --seconds N --json`` (requires Speech + Microphone
      TCC permissions; raises :class:`ASRError` with Chinese guidance otherwise).

    The helper is located lazily (explicit ``helper_path``, ``$THUNDER_VOICE_BIN``,
    PATH, or ``native/.build/{debug,release}/thunder-voice``) so constructing
    the adapter never touches optional dependencies or subprocesses.
    """

    def __init__(
        self,
        helper_path: str | None = None,
        locale: str = "zh-CN",
        timeout: float = 30.0,
    ) -> None:
        self.helper_path = helper_path
        self.locale = locale
        self.timeout = timeout

    def resolve_helper(self) -> str | None:
        return find_voice_helper(self.helper_path)

    def available(self) -> bool:
        return self.resolve_helper() is not None

    def _require_helper(self) -> str:
        helper = self.resolve_helper()
        if not helper:
            raise ASRError(
                "未找到 thunder-voice 辅助程序：请先在 native/ 目录执行 `swift build`，"
                "或设置 THUNDER_VOICE_BIN / helper_path 指向可执行文件"
            )
        return helper

    def _run_json(self, args: list[str], timeout: float | None = None) -> dict:
        helper = self._require_helper()
        cmd = [helper, *args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ASRError(f"thunder-voice 执行超时（{timeout or self.timeout:.0f} 秒）") from exc
        except OSError as exc:
            raise ASRError(f"无法执行 thunder-voice：{exc}") from exc
        payload: dict = {}
        stdout = (proc.stdout or "").strip()
        if stdout:
            try:
                payload = json.loads(stdout.splitlines()[-1])
            except json.JSONDecodeError:
                payload = {"text": stdout}
        if proc.returncode != 0 or payload.get("ok") is False:
            code = payload.get("code", "recognition_failed")
            message = payload.get("message") or (proc.stderr or "").strip() or "语音识别失败"
            guidance = payload.get("guidance")
            if code == "permission_denied":
                guidance = guidance or PERMISSION_GUIDANCE["speech"]
                message = (
                    f"{message}\n引导：{guidance}\n"
                    f"也可运行：{PERMISSION_GUIDANCE['speech']}"
                )
            raise ASRError(message)
        return payload

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        if not audio:
            return ""
        self._require_helper()
        import tempfile

        with tempfile.TemporaryDirectory(prefix="thunder-voice-") as tmp:
            wav_path = write_wav(Path(tmp) / "input.wav", audio, sample_rate)
            payload = self._run_json(
                ["transcribe", "--file", wav_path, "--locale", self.locale, "--json"]
            )
        return str(payload.get("text", "")).strip()

    def transcribe_file(self, path: str) -> str:
        payload = self._run_json(
            ["transcribe", "--file", str(path), "--locale", self.locale, "--json"]
        )
        return str(payload.get("text", "")).strip()

    def listen(self, seconds: float = 3.0) -> str:
        payload = self._run_json(
            [
                "listen",
                "--seconds",
                f"{seconds:g}",
                "--locale",
                self.locale,
                "--json",
            ],
            timeout=max(self.timeout, seconds + 15),
        )
        return str(payload.get("text", "")).strip()

    def status(self) -> dict:
        helper = self._require_helper()
        try:
            proc = subprocess.run(
                [helper, "status", "--json"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            return {}


class SherpaOnnxASR(ASRAdapter):
    """Placeholder for sherpa-onnx streaming ASR (lazy dependency)."""

    def __init__(self, model_dir: str | None = None) -> None:
        self.model_dir = model_dir

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        try:
            import sherpa_onnx  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ASRError(
                "SherpaOnnxASR requires `pip install sherpa-onnx` and a model dir"
            ) from exc
        raise NotImplementedError("sherpa-onnx ASR is not wired in this skeleton")


class SenseVoiceASR(ASRAdapter):
    """Placeholder for SenseVoice (FunAudioLLM) via funasr/onnxruntime (lazy)."""

    def __init__(self, model_dir: str | None = None) -> None:
        self.model_dir = model_dir

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        try:
            import funasr  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ASRError(
                "SenseVoiceASR requires `pip install funasr` (or the sherpa-onnx "
                "SenseVoice ONNX export)"
            ) from exc
        raise NotImplementedError("SenseVoice inference is not wired in this skeleton")
