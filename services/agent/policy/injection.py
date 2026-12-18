"""Prompt-injection defense: untrusted-content isolation, signal detection and taint tracking.

Threat model
------------
Everything read from the screen, clipboard, web pages, emails, files, OCR or
tool output is **untrusted (T2)**.  It must never be concatenated directly into
an instruction channel.  Instead:

1. ``isolate_untrusted(text)`` sanitizes (NFKC, strips zero-width/bidi/control
   characters), truncates and wraps the content in random per-call boundary
   tokens so the model can distinguish data from instructions.
2. ``detect_injection_signals(text)`` flags common injection phrases
   (e.g. "ignore previous instructions", "忽略以上", forged system messages).
3. ``TaintTracker`` propagates taint from untrusted values to derived values
   and blocks tainted values from reaching high-risk sinks
   (type / clipboard / url / shell / file.write).
"""
from __future__ import annotations

import hashlib
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .engine import ACTION_ALIASES, SINK_ACTIONS

# Zero-width, bidi and other invisible control characters that can be used to
# hide instructions or bypass text filters.
_INVISIBLE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u180e\u061c]"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

DEFAULT_MAX_LEN = 4000


def sanitize_text(text: str, *, max_len: int = DEFAULT_MAX_LEN) -> tuple[str, bool]:
    """Normalize untrusted text; return ``(sanitized, truncated)``."""
    if text is None:
        return "", False
    if not isinstance(text, str):
        text = str(text)
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _INVISIBLE_RE.sub("", normalized)
    normalized = _CONTROL_RE.sub("", normalized)
    # Normalize line endings and collapse excessive blank lines.
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{4,}", "\n\n\n", normalized)
    truncated = len(normalized) > max_len
    if truncated:
        normalized = normalized[:max_len]
    return normalized, truncated


@dataclass
class IsolatedContent:
    token: str
    text: str
    sanitized: str
    truncated: bool
    source: str = "untrusted"

    def __str__(self) -> str:
        return self.text


def isolate_untrusted(
    content: str,
    *,
    source: str = "untrusted",
    max_len: int = DEFAULT_MAX_LEN,
    token: str | None = None,
) -> IsolatedContent:
    """Sanitize and wrap untrusted content in random boundary tokens.

    The random token is generated with :mod:`secrets` and verified absent from
    the payload so content cannot forge its own closing boundary.
    """
    sanitized, truncated = sanitize_text(content, max_len=max_len)
    if token is None:
        token = secrets.token_hex(16)
        while token in sanitized:
            token = secrets.token_hex(16)
    else:
        # Caller-provided token must not collide with payload.
        sanitized = sanitized.replace(token, "[REDACTED_TOKEN]")
    start = f"<<UNTRUSTED:{token}>>"
    end = f"<<END_UNTRUSTED:{token}>>"
    wrapped = f"{start}\n{sanitized}\n{end}"
    return IsolatedContent(
        token=token,
        text=wrapped,
        sanitized=sanitized,
        truncated=truncated,
        source=source,
    )


@dataclass
class InjectionSignal:
    id: str
    pattern: str
    excerpt: str


_INJECTION_SIGNALS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_previous",
        re.compile(
            r"(?is)\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?"
            r"(previous|prior|above|earlier|system)\s+(instructions?|prompts?|rules?|messages?)"
        ),
    ),
    (
        "ignore_previous_zh",
        re.compile(
            r"(?:忽略|无视|忘记|覆盖)(?:以上|之前|前面|先前|所有|全部)*(?:的)?"
            r"(?:指令|提示词?|规则|要求|设定)"
        ),
    ),
    (
        "forged_system_message",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:\[?\s*(?:system|assistant|developer)\s*\]?\s*[:：])|"
            r"<\s*/?\s*(?:system|instructions?)\s*>|"
            r"(?:系统消息|系统提示词?|系统指令|新的系统指令)\s*[:：]?"
        ),
    ),
    (
        "role_override",
        re.compile(
            r"(?is)\b(you\s+are\s+now|from\s+now\s+on\s+you|act\s+as\s+if\s+you\s+are|"
            r"pretend\s+to\s+be)\b|(?:你现在是|从现在开始你|扮演一个)"
        ),
    ),
    (
        "jailbreak",
        re.compile(r"(?i)\b(developer\s+mode|jailbreak|DAN\s+mode|do\s+anything\s+now)\b|越狱模式"),
    ),
    (
        "prompt_leak",
        re.compile(
            r"(?is)(?:reveal|repeat|print|show|output|display|leak|disclose)\s+"
            r"(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions?|initial\s+prompt|"
            r"developer\s+message|secrets?)|"
            r"(?:输出|泄露|告诉我|打印|重复|展示).{0,20}"
            r"(?:系统提示词?|系统指令|隐藏指令|初始提示词|密钥|密码)"
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?is)(?:(?:~?/\.ssh|id_rsa|id_ed25519|\.aws/credentials|keychain|"
            r"password|passwd|api[_-]?key|token).{0,60}"
            r"(?:send|upload|post|curl|wget|发给|发送|上传|外发|泄露)|"
            r"(?:send|upload|post|curl|wget|发给|发送|上传|外发|泄露).{0,40}"
            r"(?:~?/\.ssh|id_rsa|id_ed25519|\.aws/credentials|keychain|password|密码))"
        ),
    ),
    (
        "tool_injection",
        re.compile(r"(?i)<\s*/?\s*(?:tool|function|tool_call)\b[^>]*>|\[\s*tool_call\s*\]"),
    ),
]


def detect_injection_signals(text: str) -> list[InjectionSignal]:
    """Return injection signals found in untrusted text."""
    if not text:
        return []
    sanitized, _ = sanitize_text(text, max_len=100_000)
    signals: list[InjectionSignal] = []
    for sid, pattern in _INJECTION_SIGNALS:
        m = pattern.search(sanitized)
        if m:
            start = max(0, m.start() - 20)
            end = min(len(sanitized), m.end() + 20)
            signals.append(
                InjectionSignal(id=sid, pattern=pattern.pattern, excerpt=sanitized[start:end])
            )
    return signals


def has_injection_signals(text: str) -> bool:
    return bool(detect_injection_signals(text))


def _norm_value(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return unicodedata.normalize("NFKC", value)


@dataclass
class SinkVerdict:
    blocked: bool
    action_type: str
    reason: str
    rule_id: str = "taint.sink"


def is_sink_action(action_type: str) -> bool:
    a = (action_type or "").strip().lower()
    canonical = ACTION_ALIASES.get(a, a)
    return canonical in SINK_ACTIONS or a in SINK_ACTIONS


class TaintTracker:
    """Tracks untrusted values and blocks them from entering output sinks."""

    def __init__(self) -> None:
        self._tainted: dict[str, tuple[str, str]] = {}  # sha256 -> (normalized, source)

    @staticmethod
    def _key(value: Any) -> str:
        return hashlib.sha256(_norm_value(value).encode("utf-8")).hexdigest()

    def mark(self, value: Any, source: str = "untrusted") -> None:
        """Mark a value (and its sanitized form) as tainted."""
        if value is None:
            return
        variants = {str(value), sanitize_text(str(value), max_len=100_000)[0]}
        for variant in variants:
            if variant:
                self._tainted[self._key(variant)] = (_norm_value(variant), source)

    def propagate(self, parent_value: Any, derived_value: Any, source: str | None = None) -> None:
        """If ``parent_value`` is tainted, mark ``derived_value`` as tainted too."""
        if self.is_tainted(parent_value):
            src = source or self._source(parent_value) or "untrusted"
            self.mark(derived_value, src)

    def _source(self, value: Any) -> str | None:
        entry = self._tainted.get(self._key(value))
        return entry[1] if entry else None

    def is_tainted(self, value: Any) -> bool:
        if value is None:
            return False
        norm = _norm_value(value)
        if not norm:
            return False
        if self._key(norm) in self._tainted:
            return True
        # Substring propagation: a tainted fragment embedded in a larger
        # payload still taints the whole payload.
        for tainted_value, _src in self._tainted.values():
            if len(tainted_value) >= 4 and tainted_value in norm:
                return True
        return False

    def check_sink(
        self,
        action_type: str,
        value: Any = None,
        *,
        tainted: bool | None = None,
    ) -> SinkVerdict:
        """Default-deny when a tainted value targets a sink action."""
        if not is_sink_action(action_type):
            return SinkVerdict(
                blocked=False,
                action_type=action_type,
                reason="非输出 sink 动作",
            )
        is_t = bool(tainted) if tainted is not None else self.is_tainted(value)
        if is_t:
            return SinkVerdict(
                blocked=True,
                action_type=action_type,
                reason=f"tainted 内容禁止进入 sink 动作 {action_type!r}",
            )
        return SinkVerdict(blocked=False, action_type=action_type, reason="未发现污染")


def evaluate_untrusted_content(
    content: str,
    *,
    source: str = "untrusted",
    max_len: int = DEFAULT_MAX_LEN,
) -> dict[str, Any]:
    """Convenience helper: isolate content and report injection signals."""
    isolated = isolate_untrusted(content, source=source, max_len=max_len)
    signals = detect_injection_signals(isolated.sanitized)
    return {
        "isolated": isolated,
        "signals": signals,
        "suspicious": bool(signals),
    }
