"""Confirmation token + request state machine.

The native UI (Swift/AppKit) is responsible for presenting the confirmation
card and collecting the user's click.  This module provides the security core:

* HMAC-SHA256 confirmation tokens bound to ``payload_hash`` (the canonical
  action payload), request id, expiry and a random nonce.
* TTL enforcement and single-use consumption (replay protection).
* A request state machine: ``pending -> approved | denied | expired``.
* Countdown semantics for ``CONFIRM_COUNTDOWN`` (optional enforcement).

Secret management: pass a 32-byte key from Keychain / ``THUNDER_CONFIRM_KEY``.
If omitted a process-local random key is generated (tokens do not survive a
restart, which is the safe default for tests/dev).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

TOKEN_VERSION = "v1"


class ConfirmError(RuntimeError):
    pass


class TokenError(ConfirmError):
    pass


class ConfirmState(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


@dataclass
class ConfirmRequest:
    request_id: str
    action_id: str
    payload_hash: str
    level: str
    reason: str
    created_at: float
    expires_at: float
    countdown_s: float = 0.0
    status: ConfirmState = ConfirmState.PENDING
    nonce: str = ""
    token: str | None = None
    resolved_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "action_id": self.action_id,
            "payload_hash": self.payload_hash,
            "level": self.level,
            "reason": self.reason,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "countdown_s": self.countdown_s,
            "status": self.status.value,
            "resolved_at": self.resolved_at,
        }


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def payload_hash(action: Any) -> str:
    """Canonical SHA-256 hash of an action request / dict / dataclass."""
    if hasattr(action, "to_dict") and callable(action.to_dict):
        value = action.to_dict()
    elif hasattr(action, "__dataclass_fields__"):
        import dataclasses

        value = dataclasses.asdict(action)
    else:
        value = action
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class ConfirmManager:
    def __init__(
        self,
        secret: bytes | str | None = None,
        *,
        ttl_s: float = 120.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if secret is None:
            secret = os.environ.get("THUNDER_CONFIRM_KEY", "").encode("utf-8") or None
        if secret is None:
            secret = secrets.token_bytes(32)
        if isinstance(secret, str):
            secret = secret.encode("utf-8")
        if len(secret) < 16:
            raise ValueError("confirm secret must be at least 16 bytes")
        self.secret = secret
        self.ttl_s = float(ttl_s)
        self.clock = clock
        self._requests: dict[str, ConfirmRequest] = {}
        self._by_token: dict[str, str] = {}
        self._used_tokens: set[str] = set()

    # ---- signing -----------------------------------------------------------
    def _sign(self, request_id: str, payload_hash_hex: str, expires_at_ms: int, nonce: str) -> str:
        msg = f"{TOKEN_VERSION}|{request_id}|{payload_hash_hex}|{expires_at_ms}|{nonce}".encode("utf-8")
        return hmac.new(self.secret, msg, hashlib.sha256).hexdigest()

    def issue_token(self, req: ConfirmRequest) -> str:
        expires_ms = int(req.expires_at * 1000)
        nonce = req.nonce or secrets.token_hex(12)
        req.nonce = nonce
        sig = self._sign(req.request_id, req.payload_hash, expires_ms, nonce)
        raw = f"{TOKEN_VERSION}.{req.request_id}.{expires_ms}.{nonce}.{sig}"
        req.token = raw
        self._by_token[raw] = req.request_id
        return raw

    # ---- request lifecycle -------------------------------------------------
    def create_request(
        self,
        *,
        action_id: str,
        payload_hash_hex: str,
        level: str,
        reason: str,
        ttl_s: float | None = None,
        countdown_s: float = 0.0,
    ) -> ConfirmRequest:
        now = self.clock()
        ttl = self.ttl_s if ttl_s is None else float(ttl_s)
        req = ConfirmRequest(
            request_id="cf_" + secrets.token_hex(8),
            action_id=action_id,
            payload_hash=payload_hash_hex,
            level=str(level),
            reason=reason,
            created_at=now,
            expires_at=now + ttl,
            countdown_s=float(countdown_s),
            nonce=secrets.token_hex(12),
        )
        self._requests[req.request_id] = req
        self.issue_token(req)
        return req

    def get(self, request_id: str) -> ConfirmRequest | None:
        return self._requests.get(request_id)

    def refresh_status(self, request_id: str, *, now: float | None = None) -> ConfirmState:
        req = self._requests.get(request_id)
        if req is None:
            raise ConfirmError(f"unknown confirm request: {request_id}")
        now = self.clock() if now is None else now
        if req.status is ConfirmState.PENDING and now >= req.expires_at:
            req.status = ConfirmState.EXPIRED
        return req.status

    def remaining_s(self, request_id: str, *, now: float | None = None) -> float:
        req = self._requests.get(request_id)
        if req is None:
            raise ConfirmError(f"unknown confirm request: {request_id}")
        now = self.clock() if now is None else now
        return max(0.0, req.expires_at - now)

    # ---- verification ------------------------------------------------------
    def _parse_token(self, token: str) -> tuple[str, str, int, str, str]:
        if not isinstance(token, str):
            raise TokenError("token must be a string")
        parts = token.split(".")
        if len(parts) != 5:
            raise TokenError("malformed token")
        version, request_id, expires_s, nonce, sig = parts
        if version != TOKEN_VERSION:
            raise TokenError("unsupported token version")
        try:
            expires_ms = int(expires_s)
        except ValueError as exc:
            raise TokenError("malformed expiry") from exc
        return request_id, nonce, expires_ms, sig, version

    def verify_token(
        self,
        token: str,
        *,
        payload_hash_hex: str | None = None,
        now: float | None = None,
        consume: bool = False,
    ) -> ConfirmRequest:
        """Verify token signature, binding, TTL and single-use status."""
        request_id, nonce, expires_ms, sig, _version = self._parse_token(token)
        req = self._requests.get(request_id)
        if req is None:
            raise TokenError("unknown confirm request")
        if req.status is ConfirmState.DENIED:
            raise TokenError("request was denied")
        if req.status is ConfirmState.APPROVED or token in self._used_tokens:
            raise TokenError("token already used")
        expected = self._sign(request_id, req.payload_hash, expires_ms, nonce)
        if not hmac.compare_digest(expected, sig):
            raise TokenError("invalid token signature")
        if payload_hash_hex is not None and not hmac.compare_digest(
            payload_hash_hex, req.payload_hash
        ):
            raise TokenError("payload hash mismatch")
        now = self.clock() if now is None else now
        if now >= req.expires_at or now * 1000 >= expires_ms:
            req.status = ConfirmState.EXPIRED
            raise TokenError("token expired")
        if req.status is ConfirmState.EXPIRED:
            raise TokenError("request expired")
        if req.status is ConfirmState.APPROVED:
            raise TokenError("token already used")
        if consume:
            self._used_tokens.add(token)
        return req

    def approve(
        self,
        token: str,
        *,
        payload_hash_hex: str,
        now: float | None = None,
        enforce_countdown: bool = False,
    ) -> ConfirmRequest:
        """Verify and consume a token, transitioning pending -> approved."""
        now = self.clock() if now is None else now
        req = self.verify_token(token, payload_hash_hex=payload_hash_hex, now=now)
        if enforce_countdown and req.countdown_s > 0:
            elapsed = now - req.created_at
            if elapsed < req.countdown_s:
                raise ConfirmError(
                    f"countdown not finished: {req.countdown_s - elapsed:.1f}s remaining"
                )
        req.status = ConfirmState.APPROVED
        req.resolved_at = now
        self._used_tokens.add(token)
        return req

    # Alias used by some callers.
    consume = approve

    def deny(self, request_id: str, *, now: float | None = None) -> ConfirmRequest:
        req = self._requests.get(request_id)
        if req is None:
            raise ConfirmError(f"unknown confirm request: {request_id}")
        if req.status is not ConfirmState.PENDING:
            raise ConfirmError(f"cannot deny request in state {req.status.value}")
        req.status = ConfirmState.DENIED
        req.resolved_at = self.clock() if now is None else now
        return req

    def verify_and_consume(
        self,
        token: str,
        *,
        payload_hash_hex: str,
        now: float | None = None,
        enforce_countdown: bool = False,
    ) -> ConfirmRequest:
        return self.approve(
            token,
            payload_hash_hex=payload_hash_hex,
            now=now,
            enforce_countdown=enforce_countdown,
        )


def verify_confirm_token(
    token: str,
    secret: bytes | str,
    *,
    payload_hash_hex: str,
    now: float | None = None,
) -> dict[str, Any]:
    """Stateless token verification helper (no single-use state)."""
    if isinstance(secret, str):
        secret = secret.encode("utf-8")
    parts = token.split(".") if isinstance(token, str) else []
    if len(parts) != 5:
        raise TokenError("malformed token")
    version, request_id, expires_s, nonce, sig = parts
    if version != TOKEN_VERSION:
        raise TokenError("unsupported token version")
    try:
        expires_ms = int(expires_s)
    except ValueError as exc:
        raise TokenError("malformed expiry") from exc
    msg = f"{version}|{request_id}|{payload_hash_hex}|{expires_ms}|{nonce}".encode("utf-8")
    expected = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        raise TokenError("invalid token signature")
    now = time.time() if now is None else now
    if now * 1000 >= expires_ms:
        raise TokenError("token expired")
    return {
        "request_id": request_id,
        "expires_ms": expires_ms,
        "nonce": nonce,
    }
