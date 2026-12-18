"""Hash-chained JSONL audit log with redaction and chain verification.

Each line is a self-contained JSON record::

    {"seq": 1, "ts": 1734..., "event": "policy.decision",
     "data": {...}, "prev_hash": "000...0", "hash": "..."}

``hash = sha256(canonical({seq, ts, event, data, prev_hash}))``.  Any edit,
deletion or reordering of records breaks the chain and is reported by
:func:`verify_chain`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64

_SENSITIVE_KEYS = {
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "set-cookie",
    "private_key",
    "credential",
    "credentials",
    "otp",
    "confirm_token",
    "session",
}

# PII / secret value patterns (PIPL: minimize and mask personal data).
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CN_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)")
_CN_ID_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_ASSIGN_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key)\s*[:=]\s*([^\s,;\"']+)"
)
_SECRET_PATH_RE = re.compile(
    r"(~?/(?:\.ssh|\.aws)(?:/[^\s\"']*)?|/Library/Keychains/[^\s\"']*)"
)


def redact_string(value: str) -> str:
    """Mask personal data and secrets inside a string."""
    if not value:
        return value
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", value)
    out = _CN_ID_RE.sub("[REDACTED_ID]", out)
    out = _CN_PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _CARD_RE.sub("[REDACTED_CARD]", out)
    out = _BEARER_RE.sub(lambda m: f"{m.group(1)} [REDACTED]", out)
    out = _ASSIGN_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", out)
    out = _SECRET_PATH_RE.sub("[REDACTED_PATH]", out)
    return out


def redact(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact sensitive keys and PII values."""
    if key is not None and key.lower() in _SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): redact(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    return value


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_hash(record_without_hash: dict[str, Any]) -> str:
    payload = {k: v for k, v in record_without_hash.items() if k != "hash"}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


@dataclass
class AuditVerifyResult:
    ok: bool
    count: int
    error: str | None = None
    broken_seq: int | None = None


class AuditLogger:
    """Append-only hash-chained JSONL audit logger."""

    def __init__(self, path: str | os.PathLike[str], *, clock=time.time) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._seq = 0
        self._last_hash = GENESIS_HASH
        if self.path.exists() and self.path.stat().st_size > 0:
            self._recover_tail()

    def _recover_tail(self) -> None:
        last_line = ""
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last_line = line
        if not last_line:
            return
        try:
            rec = json.loads(last_line)
            self._seq = int(rec.get("seq", 0))
            self._last_hash = str(rec.get("hash", GENESIS_HASH))
        except Exception:
            # Corrupted tail: do not trust it; verification will flag it.
            self._seq = 0
            self._last_hash = GENESIS_HASH

    def log(self, event: str, data: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
        payload = dict(data or {})
        payload.update(fields)
        self._seq += 1
        record: dict[str, Any] = {
            "seq": self._seq,
            "ts": round(self.clock(), 3),
            "event": event,
            "data": redact(payload),
            "prev_hash": self._last_hash,
        }
        record["hash"] = compute_hash(record)
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self._last_hash = record["hash"]
        return record

    def verify(self) -> AuditVerifyResult:
        return verify_chain(self.path)


def verify_chain(path: str | os.PathLike[str]) -> AuditVerifyResult:
    p = Path(path)
    if not p.exists():
        return AuditVerifyResult(ok=True, count=0)
    prev = GENESIS_HASH
    expected_seq = 1
    count = 0
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception as exc:
                return AuditVerifyResult(
                    ok=False,
                    count=count,
                    error=f"line {lineno}: invalid JSON: {exc}",
                    broken_seq=expected_seq,
                )
            count += 1
            if rec.get("seq") != expected_seq:
                return AuditVerifyResult(
                    ok=False,
                    count=count,
                    error=f"line {lineno}: seq mismatch (expected {expected_seq}, got {rec.get('seq')})",
                    broken_seq=expected_seq,
                )
            if rec.get("prev_hash") != prev:
                return AuditVerifyResult(
                    ok=False,
                    count=count,
                    error=f"line {lineno}: prev_hash mismatch",
                    broken_seq=expected_seq,
                )
            actual = rec.get("hash")
            expected = compute_hash(rec)
            if actual != expected:
                return AuditVerifyResult(
                    ok=False,
                    count=count,
                    error=f"line {lineno}: hash mismatch (record tampered)",
                    broken_seq=expected_seq,
                )
            prev = actual
            expected_seq += 1
    return AuditVerifyResult(ok=True, count=count)
