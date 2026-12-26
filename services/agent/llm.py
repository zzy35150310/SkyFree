"""OpenAI-compatible LLM adapter with thinking toggle, fake mode and JSON retry.

Supports DeepSeek (deepseek-flash non-thinking/vision, deepseek-v4-pro thinking),
Tongyi/DashScope, Doubao/Ark, Zhipu and local Ollama via base_url switching.

DeepSeek request/response conventions follow the official API docs (2026-12):
- thinking switch: top-level ``thinking: {"type": "enabled" | "disabled"}``
  (``reasoning_effort`` is optional: none/low/high/max).
- images: OpenAI-compatible content part ``{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}``.
- JSON mode: ``response_format: {"type": "json_object"}`` (prompt must mention JSON).
- usage: ``prompt_tokens`` / ``completion_tokens`` / ``prompt_cache_hit_tokens`` /
  ``prompt_cache_miss_tokens`` / ``completion_tokens_details.reasoning_tokens``.

Tool-call and image-part conventions were informed by OpenSkydive's
``server/model/compatible.py`` and ``computeruse.py`` (MIT License,
Copyright (c) 2026 deongdion); the code here is an independent implementation.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import json
import mimetypes
import re
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

try:  # httpx is optional in fake mode, but included in project deps
    import httpx
except Exception:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {
        # Official OpenAI-format base URL; /chat/completions is appended.
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
        "thinking_model": "deepseek-v4-pro",
    },
    "tongyi": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "thinking_model": "qwen3-max",
    },
    "doubao": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-seed-1-6-flash",
        "thinking_model": "doubao-seed-1-6",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
        "thinking_model": "glm-4.5",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:8b",
        "thinking_model": "qwen3:8b",
    },
    "local_proxy": {
        # 一切皆可反代（everything-can-be-proxied）本地 OpenAI 兼容接口。
        # 默认把豆包工作桌面应用转成 doubao-work 模型；API Key 由调用方注入。
        "base_url": "http://127.0.0.1:9411/v1",
        "model": "doubao-work",
        "thinking_model": "doubao-work",
    },
}


class LLMError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        body: str = "",
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.body = body
        self.retry_after = retry_after


class LLMHTTPError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class JSONParseError(LLMError):
    pass


class JSONValidationError(LLMError):
    pass


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    base_url: str = ""
    api_key: str = ""
    model: str = "deepseek-flash"
    thinking: bool | None = None
    reasoning_effort: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_backoff_s: float = 0.2
    retry_max_backoff_s: float = 30.0
    stream: bool = False
    fake: bool = False
    fake_responses: list[str | dict] = field(default_factory=list)
    fake_handler: Callable[[list[dict], bool | None], Any] | None = None
    # Prices per million tokens. When cache_hit price is 0, input price is used.
    input_cost_per_mtok: float = 0.0
    cache_hit_input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LLMConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def preset(
        cls,
        provider: str,
        *,
        api_key: str = "",
        model: str | None = None,
        thinking: bool | None = None,
        fake: bool | None = None,
        **kwargs: Any,
    ) -> "LLMConfig":
        if provider not in PROVIDER_PRESETS:
            raise ValueError(f"unknown provider: {provider}")
        preset = PROVIDER_PRESETS[provider]
        if model is None:
            model = preset["thinking_model"] if thinking else preset["model"]
        if provider == "ollama" and not api_key:
            api_key = "ollama"  # Ollama ignores auth but OpenAI SDKs require a value
        is_fake = fake if fake is not None else not api_key
        return cls(
            provider=provider,
            base_url=kwargs.pop("base_url", preset["base_url"]),
            api_key=api_key,
            model=model,
            thinking=thinking,
            fake=bool(is_fake),
            **kwargs,
        )

    @property
    def is_fake(self) -> bool:
        return self.fake or not self.api_key or self.base_url.startswith("fake://")


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    thinking: bool = False
    fake: bool = False
    cost_usd: float = 0.0
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 1
    raw: dict[str, Any] = field(default_factory=dict)


_IMAGE_MIME_BY_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"RIFF", "image/webp"),
)


def _sniff_mime(data: bytes) -> str:
    for magic, mime in _IMAGE_MIME_BY_MAGIC:
        if data.startswith(magic):
            return mime
    return "application/octet-stream"


def image_data_url(image: bytes | bytearray | str | Path, mime: str | None = None) -> str:
    """Convert bytes/path/URL to an OpenAI-compatible image URL or data URL."""
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
        media_type = mime or _sniff_mime(raw)
        return f"data:{media_type};base64,{base64.b64encode(raw).decode('ascii')}"
    text = str(image)
    if text.startswith(("http://", "https://", "data:")):
        return text
    path = Path(text).expanduser()
    if path.is_file():
        raw = path.read_bytes()
        media_type = (
            mime
            or mimetypes.guess_type(path.name)[0]
            or _sniff_mime(raw)
        )
        return f"data:{media_type};base64,{base64.b64encode(raw).decode('ascii')}"
    raise LLMError(f"image is neither URL, data URL, bytes nor existing file: {text[:120]}")


def image_part(
    image: bytes | bytearray | str | Path,
    *,
    mime: str | None = None,
    detail: str = "auto",
) -> dict[str, Any]:
    """Build a DeepSeek/OpenAI-compatible image content part."""
    part: dict[str, Any] = {
        "type": "image_url",
        "image_url": {"url": image_data_url(image, mime)},
    }
    if detail:
        part["image_url"]["detail"] = detail
    return part


def user_message_with_images(
    text: str,
    images: Iterable[bytes | bytearray | str | Path] = (),
    *,
    detail: str = "auto",
) -> dict[str, Any]:
    """Build a user message containing text plus optional images."""
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for image in images:
        parts.append(image_part(image, detail=detail))
    return {"role": "user", "content": parts}


def _normalize_content_part(part: Any) -> Any:
    if not isinstance(part, dict):
        return part
    # Allow shorthand {"type": "image", "image": <bytes/path/url>}.
    if part.get("type") == "image" and "image" in part:
        return image_part(part["image"], mime=part.get("mime"), detail=part.get("detail", "auto"))
    return part


def _normalize_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            msg = {**msg, "content": [_normalize_content_part(p) for p in content]}
        normalized.append(msg)
    return normalized


def _messages_have_images(messages: list[dict]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "file"):
                    return True
    return False


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - time.time())
    except Exception:  # noqa: BLE001
        return None


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "::1") or host.startswith("127.")


@dataclass
class LLMJsonResponse:
    data: dict[str, Any]
    response: LLMResponse
    attempts: int


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from text (handles code fences / prose)."""
    if not isinstance(text, str):
        raise JSONParseError("content is not text")
    stripped = text.strip()
    candidates: list[str] = []
    fence = _FENCE_RE.search(stripped)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(stripped)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    last_err: Exception | None = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception as exc:
            last_err = exc
            continue
        if isinstance(obj, dict):
            return obj
        last_err = JSONParseError(f"expected JSON object, got {type(obj).__name__}")
    raise JSONParseError(f"could not parse JSON object: {last_err}")


class LLMClient:
    """Async OpenAI-compatible chat client."""

    def __init__(self, config: LLMConfig, http_client: Any = None) -> None:
        self.config = config
        self._http = http_client
        self._fake_queue: list[str | dict] = list(config.fake_responses)
        self._fake_calls: int = 0
        self.call_count = 0
        self.last_request: dict[str, Any] | None = None

    @property
    def fake(self) -> bool:
        return self.config.is_fake

    async def _fake_response(self, messages: list[dict], thinking: bool | None) -> LLMResponse:
        self._fake_calls += 1
        handler = self.config.fake_handler
        if handler is not None:
            value = handler(messages, thinking)
            if inspect.isawaitable(value):
                value = await value
        elif self._fake_queue:
            value = self._fake_queue.pop(0)
        else:
            value = {"ok": True, "fake": True}
        if isinstance(value, str):
            content = value
        else:
            content = json.dumps(value, ensure_ascii=False)
        return LLMResponse(
            content=content,
            model=self.config.model,
            usage=LLMUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            thinking=bool(thinking),
            fake=True,
            cost_usd=0.0,
            raw={"fake": True},
        )

    def build_payload(
        self,
        messages: list[dict],
        *,
        thinking: bool | None = None,
        json_mode: bool = False,
        stream: bool | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        think = self.config.thinking if thinking is None else thinking
        use_stream = self.config.stream if stream is None else stream
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": _normalize_messages(messages),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
            "stream": bool(use_stream),
        }
        if use_stream:
            payload["stream_options"] = {"include_usage": True}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if think is not None:
            # DeepSeek official switch: {"thinking": {"type": "enabled"|"disabled"}}.
            # Compatible providers ignore unknown fields.
            payload["thinking"] = {"type": "enabled" if think else "disabled"}
        effort = self.config.reasoning_effort if reasoning_effort is None else reasoning_effort
        if effort is not None:
            payload["reasoning_effort"] = effort
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        return payload

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _compute_cost(self, usage: LLMUsage) -> float:
        hit = max(0, usage.cache_hit_tokens)
        miss = usage.cache_miss_tokens
        if hit or miss:
            miss = max(0, miss)
        else:
            miss = max(0, usage.prompt_tokens)
        hit_price = (
            self.config.cache_hit_input_cost_per_mtok
            or self.config.input_cost_per_mtok
        )
        return (
            hit * hit_price
            + miss * self.config.input_cost_per_mtok
            + usage.completion_tokens * self.config.output_cost_per_mtok
        ) / 1_000_000.0

    @staticmethod
    def _parse_usage(usage_raw: dict[str, Any]) -> LLMUsage:
        details = usage_raw.get("prompt_tokens_details") or {}
        completion_details = usage_raw.get("completion_tokens_details") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage_raw.get("completion_tokens", 0) or 0)
        total_tokens = int(usage_raw.get("total_tokens", 0) or 0)
        cache_hit = usage_raw.get("prompt_cache_hit_tokens")
        if cache_hit is None:
            cache_hit = details.get("cached_tokens", 0)
        cache_miss = usage_raw.get("prompt_cache_miss_tokens")
        if cache_miss is None:
            cache_miss = max(0, prompt_tokens - int(cache_hit or 0))
        reasoning = completion_details.get("reasoning_tokens", 0) or 0
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens
        return LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cache_hit_tokens=int(cache_hit or 0),
            cache_miss_tokens=int(cache_miss or 0),
            reasoning_tokens=int(reasoning),
        )

    def _response_from_data(
        self,
        data: dict[str, Any],
        *,
        thinking: bool | None,
        attempts: int,
    ) -> LLMResponse:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = self._parse_usage(data.get("usage") or {})
        think = self.config.thinking if thinking is None else thinking
        return LLMResponse(
            content=msg.get("content") or "",
            model=data.get("model", self.config.model),
            usage=usage,
            thinking=bool(think),
            fake=False,
            cost_usd=self._compute_cost(usage),
            reasoning_content=msg.get("reasoning_content") or "",
            tool_calls=list(msg.get("tool_calls") or []),
            attempts=attempts,
            raw=data,
        )

    async def _complete_once(
        self,
        client: Any,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        thinking: bool | None,
        attempts: int,
    ) -> LLMResponse:
        timeout = self.config.timeout_s
        if not payload.get("stream"):
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code >= 400:
                body = resp.text
                retryable = resp.status_code == 429 or resp.status_code >= 500
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                err = LLMHTTPError(
                    f"HTTP {resp.status_code}: {body[:500]}",
                    status=resp.status_code,
                    retryable=retryable,
                    body=body,
                )
                err.retry_after = retry_after  # type: ignore[attr-defined]
                raise err
            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001
                raise LLMError(f"invalid JSON response: {exc}", retryable=False) from exc
            return self._response_from_data(data, thinking=thinking, attempts=attempts)

        async with client.stream(
            "POST", url, headers=headers, json=payload, timeout=timeout
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                retryable = resp.status_code == 429 or resp.status_code >= 500
                err = LLMHTTPError(
                    f"HTTP {resp.status_code}: {body[:500]}",
                    status=resp.status_code,
                    retryable=retryable,
                    body=body,
                )
                err.retry_after = _parse_retry_after(  # type: ignore[attr-defined]
                    resp.headers.get("retry-after")
                )
                raise err
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: dict[int, dict[str, Any]] = {}
            usage_raw: dict[str, Any] = {}
            model = self.config.model
            raw_chunks: list[dict[str, Any]] = []
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except Exception:  # noqa: BLE001
                    continue
                raw_chunks.append(chunk)
                model = chunk.get("model", model)
                if chunk.get("usage"):
                    usage_raw = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
            usage = self._parse_usage(usage_raw)
            think = self.config.thinking if thinking is None else thinking
            data = {
                "model": model,
                "choices": [
                    {
                        "message": {
                            "content": "".join(content_parts),
                            "reasoning_content": "".join(reasoning_parts),
                            "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
                        }
                    }
                ],
                "usage": usage_raw,
                "stream_chunks": len(raw_chunks),
            }
            return LLMResponse(
                content="".join(content_parts),
                model=model,
                usage=usage,
                thinking=bool(think),
                fake=False,
                cost_usd=self._compute_cost(usage),
                reasoning_content="".join(reasoning_parts),
                tool_calls=[tool_calls[i] for i in sorted(tool_calls)],
                attempts=attempts,
                raw=data,
            )

    async def complete(
        self,
        messages: list[dict],
        *,
        thinking: bool | None = None,
        json_mode: bool = False,
        stream: bool | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        if self.fake:
            await asyncio.sleep(0)
            return await self._fake_response(messages, thinking)

        payload = self.build_payload(
            messages,
            thinking=thinking,
            json_mode=json_mode,
            stream=stream,
            tools=tools,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
        )
        self.last_request = payload
        if httpx is None:
            raise LLMError("httpx is required for real LLM calls")
        url = self._endpoint()
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        client = self._http
        owns = client is None
        if owns:
            # Local mock/Ollama endpoints must bypass system/env proxies.
            client = httpx.AsyncClient(
                timeout=self.config.timeout_s,
                trust_env=not _is_loopback_url(self.config.base_url),
            )
        try:
            last_err: Exception | None = None
            self.last_retry_delays = []
            for attempt in range(self.config.max_retries + 1):
                try:
                    return await self._complete_once(
                        client,
                        url,
                        headers,
                        payload,
                        thinking=thinking,
                        attempts=attempt + 1,
                    )
                except asyncio.CancelledError:
                    raise
                except LLMError as exc:
                    last_err = exc
                    retryable = exc.retryable
                    retry_after = getattr(exc, "retry_after", None)
                except Exception as exc:  # noqa: BLE001 - transport/timeout errors
                    if httpx is not None and isinstance(exc, httpx.TimeoutException):
                        last_err = LLMTimeoutError(
                            f"LLM request timed out after {self.config.timeout_s}s",
                            retryable=True,
                        )
                    else:
                        last_err = LLMError(
                            f"LLM transport error: {type(exc).__name__}: {exc}",
                            retryable=True,
                        )
                    retryable = True
                    retry_after = None
                if not retryable or attempt >= self.config.max_retries:
                    raise last_err
                delay = self.config.retry_backoff_s * (2**attempt)
                if retry_after is not None:
                    delay = max(delay, retry_after)
                delay = min(delay, self.config.retry_max_backoff_s)
                self.last_retry_delays.append(delay)
                await asyncio.sleep(delay)
            raise LLMError(f"LLM request failed after retries: {last_err}")
        finally:
            if owns:
                await client.aclose()

    async def complete_json(
        self,
        messages: list[dict],
        *,
        validator: Callable[[dict[str, Any]], Any] | None = None,
        thinking: bool | None = None,
        max_validation_retries: int | None = None,
    ) -> LLMJsonResponse:
        """Call chat completions and parse/validate a JSON object, retrying on failure.

        validator may raise or return False on invalid data; returns normalized
        data (validator's return value if not None/True, otherwise parsed dict).
        """
        retries = (
            self.config.max_retries
            if max_validation_retries is None
            else max_validation_retries
        )
        convo = list(messages)
        last_err: Exception | None = None
        for attempt in range(1, retries + 2):
            resp = await self.complete(convo, thinking=thinking, json_mode=True)
            try:
                data = extract_json(resp.content)
                validated: Any = data
                if validator is not None:
                    result = validator(data)
                    if result is False:
                        raise JSONValidationError("validator returned False")
                    if result is not None and result is not True:
                        validated = result
                if not isinstance(validated, dict):
                    if hasattr(validated, "model_dump"):
                        validated = validated.model_dump(by_alias=True)
                    elif isinstance(validated, dict):
                        pass
                return LLMJsonResponse(data=validated, response=resp, attempts=attempt)
            except Exception as exc:  # noqa: BLE001 - retry parse/validation errors
                last_err = exc
                if attempt <= retries:
                    convo = convo + [
                        {"role": "assistant", "content": resp.content},
                        {
                            "role": "user",
                            "content": (
                                "Your previous output was invalid JSON or failed "
                                f"validation ({exc}). Reply with ONLY a valid JSON object."
                            ),
                        },
                    ]
        raise JSONValidationError(
            f"JSON output invalid after {retries + 1} attempt(s): {last_err}"
        )


def make_pydantic_validator(model_cls: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a validator that parses with a pydantic model and dumps by alias."""

    def validate(data: dict[str, Any]) -> dict[str, Any]:
        obj = model_cls.model_validate(data)
        return obj.model_dump(by_alias=True)

    return validate


def estimate_tokens(text: str) -> int:
    """Rough offline token estimate (chars/4)."""
    return max(1, len(text) // 4)
