"""Keyword spotting: text-level wake/interrupt matching + optional sherpa-onnx KWS."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

KWSKind = Literal["wake", "interrupt"]

DEFAULT_WAKE_WORDS = ("SkyFree", "小飞")
DEFAULT_INTERRUPT_WORDS = ("停", "暂停", "停止", "别说了")

_PUNCT_RE = re.compile(r"[\s，。,.!！?？、；;：:~～]+")


def normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", text).strip()


@dataclass
class KWSResult:
    kind: KWSKind | None = None
    keyword: str | None = None
    remainder: str = ""

    @property
    def matched(self) -> bool:
        return self.kind is not None


class KeywordMatcher:
    """Text-level keyword matcher for wake words and interrupt commands."""

    def __init__(
        self,
        wake_words: Sequence[str] = DEFAULT_WAKE_WORDS,
        interrupt_words: Sequence[str] = DEFAULT_INTERRUPT_WORDS,
    ) -> None:
        self.wake_words = tuple(wake_words)
        self.interrupt_words = tuple(interrupt_words)

    def match(self, text: str) -> KWSResult:
        raw = (text or "").strip()
        norm = normalize_text(raw)
        if not norm:
            return KWSResult()
        if norm in self.interrupt_words:
            return KWSResult("interrupt", norm)
        folded = norm.lower()
        for word in self.wake_words:
            idx = folded.find(word.lower())
            if idx != -1:
                remainder = norm[idx + len(word) :]
                return KWSResult("wake", word, remainder)
        for word in self.interrupt_words:
            if word in norm:
                return KWSResult("interrupt", word)
        return KWSResult()

    def strip_wake_word(self, text: str) -> str | None:
        res = self.match(text)
        if res.kind != "wake":
            return None
        return res.remainder


class SherpaOnnxKWSAdapter:
    """Placeholder for sherpa-onnx keyword spotting (lazy dependency).

    Expected usage: build ``sherpa_onnx.KeywordSpotter`` with a ``keywords.txt``
    (tokens + :boosting) and feed int16 frames; map detected keyword to
    :class:`KWSResult`.
    """

    def __init__(self, keywords_file: str | None = None) -> None:
        self.keywords_file = keywords_file
        self._spotter: Any = None

    def _load(self) -> Any:
        try:
            import sherpa_onnx  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "SherpaOnnxKWSAdapter requires `pip install sherpa-onnx`"
            ) from exc
        raise NotImplementedError("sherpa-onnx KWS is not wired in this skeleton")

    def feed(self, frame: Sequence[float]) -> KWSResult:  # pragma: no cover - optional dep
        self._load()
        return KWSResult()
