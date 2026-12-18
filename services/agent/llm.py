"""OpenAI-compatible LLM adapter with thinking toggle, fake mode and JSON retry.

Supports DeepSeek (deepseek-flash non-thinking, deepseek-v4-pro thinking),
Tongyi/DashScope, Doubao/Ark, Zhipu and local Ollama via base_url switching.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

try:  # httpx is optional in fake mode, but included in project deps
    import httpx
except Exception:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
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
}


class LLMError(RuntimeError):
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
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_backoff_s: float = 0.2
    fake: bool = False
    fake_responses: list[str | dict] = field(default_factory=list)
    fake_handler: Callable[[list[dict], bool | None], Any] | None = None
    input_cost_per_mtok: float = 0.0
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

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    thinking: bool = False
    fake: bool = False
    cost_usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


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
    ) -> dict[str, Any]:
        think = self.config.thinking if thinking is None else thinking
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if think is not None:
            # DeepSeek v3.2 style toggle; compatible providers ignore unknown fields.
            payload["thinking"] = {"type": "enabled" if think else "disabled"}
        return payload

    async def complete(
        self,
        messages: list[dict],
        *,
        thinking: bool | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.call_count += 1
        if self.fake:
            await asyncio.sleep(0)
            return await self._fake_response(messages, thinking)

        payload = self.build_payload(messages, thinking=thinking, json_mode=json_mode)
        self.last_request = payload
        if httpx is None:
            raise LLMError("httpx is required for real LLM calls")
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        client = self._http
        owns = client is None
        if owns:
            client = httpx.AsyncClient(timeout=self.config.timeout_s)
        try:
            last_err: Exception | None = None
            for attempt in range(self.config.max_retries + 1):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code >= 400:
                        raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                    data = resp.json()
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    usage_raw = data.get("usage") or {}
                    usage = LLMUsage(
                        prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                        completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                        total_tokens=int(usage_raw.get("total_tokens", 0)),
                    )
                    if usage.total_tokens == 0:
                        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
                    cost = (
                        usage.prompt_tokens * self.config.input_cost_per_mtok
                        + usage.completion_tokens * self.config.output_cost_per_mtok
                    ) / 1_000_000.0
                    return LLMResponse(
                        content=content,
                        model=data.get("model", self.config.model),
                        usage=usage,
                        thinking=bool(
                            self.config.thinking if thinking is None else thinking
                        ),
                        fake=False,
                        cost_usd=cost,
                        raw=data,
                    )
                except Exception as exc:  # noqa: BLE001 - retry transport errors
                    last_err = exc
                    if attempt < self.config.max_retries:
                        await asyncio.sleep(self.config.retry_backoff_s * (2**attempt))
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
