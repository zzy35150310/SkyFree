"""TTS adapter interface, sentence streaming splitter and optional backends."""
from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from typing import AsyncIterator, Sequence

_SENTENCE_END = re.compile(r"[。！？!?；;\n]+|\.(?=\s|$)")
_CLAUSE_END = re.compile(r"[，,、：:]")


def split_sentences(text: str, max_chars: int = 80) -> list[str]:
    """Split text into speakable sentences, keeping terminal punctuation.

    Chinese/English sentence terminators end a chunk; overly long chunks are
    further split on clause punctuation so TTS can start early.
    """
    text = (text or "").strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        chunk = text[start : m.end()].strip()
        if chunk:
            sentences.append(chunk)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)

    result: list[str] = []
    for s in sentences:
        if len(s) <= max_chars:
            result.append(s)
            continue
        parts: list[str] = []
        pstart = 0
        for m in _CLAUSE_END.finditer(s):
            part = s[pstart : m.end()].strip()
            if part:
                parts.append(part)
            pstart = m.end()
        tail2 = s[pstart:].strip()
        if tail2:
            parts.append(tail2)
        result.extend(parts or [s])
    return result


class SentenceChunker:
    """Incremental splitter for streaming LLM deltas."""

    def __init__(self, max_chars: int = 80) -> None:
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        out: list[str] = []
        while True:
            m = _SENTENCE_END.search(self._buffer)
            if not m:
                break
            chunk = self._buffer[: m.end()].strip()
            self._buffer = self._buffer[m.end() :]
            if chunk:
                out.extend(split_sentences(chunk, self.max_chars))
        return out

    def flush(self) -> list[str]:
        rest = self._buffer.strip()
        self._buffer = ""
        return split_sentences(rest, self.max_chars) if rest else []


class TTSAdapter:
    def stream(self, text: str) -> AsyncIterator[bytes]:
        raise NotImplementedError


class FakeTTS(TTSAdapter):
    """Records spoken text; optional delay for barge-in tests."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.spoken: list[str] = []
        self.completed: int = 0
        self.cancelled: int = 0

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        self.spoken.append(text)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield f"audio:{text}".encode("utf-8")
            self.completed += 1
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class AVSpeechTTS(TTSAdapter):
    """Real macOS local TTS backed by the system ``say`` CLI (AVSpeechSynthesizer).

    - Chinese by default: prefers the system ``Tingting`` (zh_CN) voice when
      present, or pass ``voice=...`` explicitly.
    - Streaming by sentence: each call to ``stream`` splits its input with
      ``split_sentences`` and speaks sequentially, yielding after each chunk so
      the pipeline can cancel (barge-in) between sentences.
    - Offline, no network, no extra Python dependencies.
    - Optional ``output_path`` writes synthesized audio (WAVE/AIFF) instead of
      playing through the speakers, useful for demos/tests.
    """

    _voices_cache: list[str] | None = None

    def __init__(
        self,
        voice: str | None = None,
        rate: int | None = None,
        *,
        output_path: str | None = None,
        auto_voice: bool = True,
        prefer_voice: str = "Tingting",
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.output_path = output_path
        self.auto_voice = auto_voice
        self.prefer_voice = prefer_voice
        self.spoken: list[str] = []

    def available(self) -> bool:
        return shutil.which("say") is not None

    @classmethod
    def available_voices(cls, refresh: bool = False) -> list[str]:
        if cls._voices_cache is not None and not refresh:
            return cls._voices_cache
        if shutil.which("say") is None:
            cls._voices_cache = []
            return cls._voices_cache
        try:
            out = subprocess.run(
                ["say", "-v", "?"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        voices: list[str] = []
        for line in out.splitlines():
            parts = line.split()
            if parts:
                voices.append(parts[0])
        cls._voices_cache = voices
        return voices

    def resolve_voice(self) -> str | None:
        if self.voice:
            return self.voice
        if not self.auto_voice:
            return None
        if self.prefer_voice in self.available_voices():
            return self.prefer_voice
        return None

    def _base_cmd(self) -> list[str]:
        cmd = ["say"]
        voice = self.resolve_voice()
        if voice:
            cmd += ["-v", voice]
        if self.rate:
            cmd += ["-r", str(self.rate)]
        return cmd

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        if not self.available():
            raise RuntimeError(
                "AVSpeechTTS requires macOS `say` (AVSpeechSynthesizer); not found in PATH"
            )
        sentences = split_sentences(text) or ([text.strip()] if text.strip() else [])
        if not sentences:
            return
        base = self._base_cmd()
        for sentence in sentences:
            cmd = list(base)
            if self.output_path:
                cmd += [
                    "-o",
                    self.output_path,
                    "--file-format=WAVE",
                    "--data-format=LEI16@22050",
                ]
            cmd.append(sentence)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            self.spoken.append(sentence)
            try:
                _, stderr = await proc.communicate()
            except asyncio.CancelledError:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                raise
            if proc.returncode != 0:
                detail = (stderr or b"").decode("utf-8", "replace").strip()
                raise RuntimeError(
                    f"say failed (exit {proc.returncode}): {detail or 'unknown error'}"
                )
            yield b""

    async def speak(self, text: str) -> None:
        """Speak all sentences and drain the stream."""
        async for _ in self.stream(text):
            pass

    def synthesize_to_file(self, text: str, path: str) -> str:
        """Synchronously synthesize ``text`` to a WAVE file via ``say -o``."""
        if not self.available():
            raise RuntimeError("AVSpeechTTS requires macOS `say`")
        cmd = self._base_cmd() + [
            "-o",
            path,
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            text,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"say failed (exit {proc.returncode}): {proc.stderr.strip() or 'unknown error'}"
            )
        return path


class CosyVoiceTTS(TTSAdapter):
    """Placeholder for CosyVoice cloud/local HTTP streaming TTS."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        voice: str = "中文女",
    ) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self.voice = voice

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        if not self.endpoint:
            raise RuntimeError(
                "CosyVoiceTTS requires a configured endpoint (cloud or local server)"
            )
        try:
            import httpx  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError("CosyVoiceTTS requires httpx") from exc
        raise NotImplementedError("CosyVoice streaming client is not wired in this skeleton")
        yield b""  # pragma: no cover


def split_stream_text(chunks: Sequence[str]) -> list[str]:
    """Convenience helper: split a sequence of deltas into sentences."""
    chunker = SentenceChunker()
    out: list[str] = []
    for c in chunks:
        out.extend(chunker.feed(c))
    out.extend(chunker.flush())
    return out
