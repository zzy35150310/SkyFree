"""TTS adapter interface, sentence streaming splitter and optional backends."""
from __future__ import annotations

import asyncio
import re
import shutil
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
    """macOS AVSpeechSynthesizer via the optional ``say`` CLI (subprocess).

    Real AVSpeechSynthesizer binding would use PyObjC; this skeleton shells out
    to ``say`` when available and falls back with a clear error otherwise.
    """

    def __init__(self, voice: str | None = None, rate: int | None = None) -> None:
        self.voice = voice
        self.rate = rate

    def available(self) -> bool:
        return shutil.which("say") is not None

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        if not self.available():
            raise RuntimeError("AVSpeechTTS requires macOS `say` or PyObjC AVFoundation")
        cmd = ["say"]
        if self.voice:
            cmd += ["-v", self.voice]
        if self.rate:
            cmd += ["-r", str(self.rate)]
        cmd.append(text)
        proc = await asyncio.create_subprocess_exec(*cmd)
        await proc.wait()
        yield b""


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
