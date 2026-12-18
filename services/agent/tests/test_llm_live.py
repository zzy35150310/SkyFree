"""Offline integration tests for the real DeepSeek HTTP path.

A local ``http.server`` implements a minimal OpenAI-compatible endpoint so no
network access or API key is required. These tests exercise request payloads
(thinking switch, image_url base64, JSON mode, tools), retries/backoff, usage
parsing, cost calculation, streaming and timeouts.
"""
from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from services.agent.llm import (
    LLMClient,
    LLMConfig,
    LLMHTTPError,
    LLMTimeoutError,
    image_data_url,
    image_part,
    user_message_with_images,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _completion(
    content: str = "ok",
    *,
    usage: dict[str, Any] | None = None,
    model: str = "deepseek-flash",
    message_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if message_extra:
        message.update(message_extra)
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": usage
        or {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 10,
        },
    }


class _Server(ThreadingHTTPServer):
    daemon_threads = True


class MockOpenAIServer:
    """Queue-driven local OpenAI-compatible HTTP server."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.queue: list[dict[str, Any]] = []
        state = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw)
                except Exception:  # noqa: BLE001
                    body = raw.decode("utf-8", errors="replace")
                headers = {k.lower(): v for k, v in self.headers.items()}
                state.requests.append({"path": self.path, "headers": headers, "body": body})
                item = (
                    state.queue.pop(0)
                    if state.queue
                    else {"status": 200, "json": _completion()}
                )
                delay = float(item.get("delay", 0.0))
                if delay:
                    time.sleep(delay)
                try:
                    self._respond(item)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _respond(self, item: dict[str, Any]) -> None:
                if "sse" in item:
                    chunks = "".join(
                        f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        for chunk in item["sse"]
                    ) + "data: [DONE]\n\n"
                    payload = chunks.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                status = int(item.get("status", 200))
                payload = json.dumps(item.get("json", {})).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for key, value in (item.get("headers") or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(payload)

        self._server = _Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> "MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def _config(base_url: str, **kwargs: Any) -> LLMConfig:
    defaults: dict[str, Any] = {
        "provider": "deepseek",
        "base_url": base_url,
        "api_key": "test-key",
        "model": "deepseek-flash",
        "thinking": False,
        "timeout_s": 2.0,
        "max_retries": 2,
        "retry_backoff_s": 0.01,
    }
    defaults.update(kwargs)
    return LLMConfig(**defaults)


def test_preset_and_endpoint_use_official_deepseek_base_url():
    cfg = LLMConfig.preset("deepseek", api_key="k", thinking=False)
    assert cfg.base_url == "https://api.deepseek.com"
    assert cfg.model == "deepseek-flash"
    assert LLMClient(cfg)._endpoint() == "https://api.deepseek.com/chat/completions"
    cfg_think = LLMConfig.preset("deepseek", api_key="k", thinking=True)
    assert cfg_think.model == "deepseek-v4-pro"


def test_non_thinking_json_request_and_usage_cost():
    with MockOpenAIServer() as srv:
        srv.queue.append(
            {
                "json": _completion(
                    '{"ok": true}',
                    usage={
                        "prompt_tokens": 1000,
                        "completion_tokens": 200,
                        "total_tokens": 1200,
                        "prompt_cache_hit_tokens": 400,
                        "prompt_cache_miss_tokens": 600,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                )
            }
        )
        llm = LLMClient(
            _config(
                srv.base_url,
                input_cost_per_mtok=2.0,
                cache_hit_input_cost_per_mtok=0.04,
                output_cost_per_mtok=8.0,
            )
        )
        res = asyncio.run(
            llm.complete(
                [{"role": "user", "content": "Reply with JSON only"}],
                thinking=False,
                json_mode=True,
            )
        )

        assert len(srv.requests) == 1
        req = srv.requests[0]
        assert req["path"] == "/v1/chat/completions"
        assert req["headers"]["authorization"] == "Bearer test-key"
        body = req["body"]
        assert body["model"] == "deepseek-flash"
        assert body["thinking"] == {"type": "disabled"}
        assert body["response_format"] == {"type": "json_object"}
        assert body["stream"] is False
        assert "stream_options" not in body

        assert res.content == '{"ok": true}'
        assert res.usage.prompt_tokens == 1000
        assert res.usage.completion_tokens == 200
        assert res.usage.total_tokens == 1200
        assert res.usage.cache_hit_tokens == 400
        assert res.usage.cache_miss_tokens == 600
        # (400 * 0.04 + 600 * 2.0 + 200 * 8.0) / 1e6
        assert res.cost_usd == pytest.approx(0.002816)
        assert res.attempts == 1


def test_thinking_model_tools_and_reasoning_content():
    with MockOpenAIServer() as srv:
        srv.queue.append(
            {
                "json": _completion(
                    "",
                    model="deepseek-v4-pro",
                    message_extra={
                        "reasoning_content": "I should call the weather tool.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Hangzhou"}',
                                },
                            }
                        ],
                    },
                )
            }
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        llm = LLMClient(
            _config(
                srv.base_url,
                model="deepseek-v4-pro",
                thinking=True,
                reasoning_effort="high",
            )
        )
        res = asyncio.run(
            llm.complete(
                [{"role": "user", "content": "weather?"}],
                thinking=True,
                tools=tools,
                tool_choice="auto",
            )
        )
        body = srv.requests[0]["body"]
        assert body["model"] == "deepseek-v4-pro"
        assert body["thinking"] == {"type": "enabled"}
        assert body["reasoning_effort"] == "high"
        assert body["tools"] == tools
        assert body["tool_choice"] == "auto"
        assert res.thinking is True
        assert res.model == "deepseek-v4-pro"
        assert res.reasoning_content == "I should call the weather tool."
        assert res.tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(res.tool_calls[0]["function"]["arguments"]) == {
            "city": "Hangzhou"
        }


def test_vision_image_url_base64_part(tmp_path):
    image_file = tmp_path / "pixel.png"
    image_file.write_bytes(PNG_BYTES)
    with MockOpenAIServer() as srv:
        llm = LLMClient(_config(srv.base_url, thinking=False))
        messages = [
            {
                "role": "system",
                "content": "You are a GUI agent.",
            },
            user_message_with_images("What is on screen?", [PNG_BYTES, image_file]),
        ]
        asyncio.run(llm.complete(messages, thinking=False))

        body = srv.requests[0]["body"]
        assert body["model"] == "deepseek-flash"
        assert body["thinking"] == {"type": "disabled"}
        parts = body["messages"][1]["content"]
        assert parts[0] == {"type": "text", "text": "What is on screen?"}
        assert parts[1]["type"] == "image_url"
        url = parts[1]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == PNG_BYTES
        assert parts[1]["image_url"]["detail"] == "auto"
        assert parts[2]["image_url"]["url"] == url

    # Shorthand {"type": "image", "image": ...} is normalized as well.
    assert image_data_url("https://example.com/a.png") == "https://example.com/a.png"
    part = image_part(PNG_BYTES)
    assert part["type"] == "image_url"


def test_retry_on_5xx_then_success():
    with MockOpenAIServer() as srv:
        srv.queue.extend(
            [
                {"status": 503, "json": {"error": {"message": "overloaded"}}},
                {"status": 500, "json": {"error": {"message": "server error"}}},
                {"json": _completion("recovered")},
            ]
        )
        llm = LLMClient(_config(srv.base_url, max_retries=2, retry_backoff_s=0.01))
        res = asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
        assert res.content == "recovered"
        assert res.attempts == 3
        assert len(srv.requests) == 3
        assert len(llm.last_retry_delays) == 2
        assert llm.last_retry_delays[0] == pytest.approx(0.01)
        assert llm.last_retry_delays[1] == pytest.approx(0.02)


def test_400_is_not_retried():
    with MockOpenAIServer() as srv:
        srv.queue.append({"status": 400, "json": {"error": {"message": "bad request"}}})
        llm = LLMClient(_config(srv.base_url, max_retries=3, retry_backoff_s=0.01))
        with pytest.raises(LLMHTTPError) as exc_info:
            asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
        assert exc_info.value.status == 400
        assert exc_info.value.retryable is False
        assert len(srv.requests) == 1


def test_429_backoff_honors_retry_after():
    with MockOpenAIServer() as srv:
        srv.queue.extend(
            [
                {
                    "status": 429,
                    "headers": {"Retry-After": "0.08"},
                    "json": {"error": {"message": "rate limited"}},
                },
                {"json": _completion("after 429")},
            ]
        )
        llm = LLMClient(_config(srv.base_url, max_retries=2, retry_backoff_s=0.01))
        start = time.monotonic()
        res = asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
        elapsed = time.monotonic() - start
        assert res.content == "after 429"
        assert res.attempts == 2
        assert llm.last_retry_delays == [pytest.approx(0.08)]
        assert elapsed >= 0.07


def test_429_exhausted_raises_http_error():
    with MockOpenAIServer() as srv:
        srv.queue.extend(
            [
                {"status": 429, "json": {"error": {"message": "limited"}}},
                {"status": 429, "json": {"error": {"message": "limited"}}},
            ]
        )
        llm = LLMClient(_config(srv.base_url, max_retries=1, retry_backoff_s=0.01))
        with pytest.raises(LLMHTTPError) as exc_info:
            asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
        assert exc_info.value.status == 429
        assert exc_info.value.retryable is True
        assert len(srv.requests) == 2


def test_timeout_retries_and_raises():
    with MockOpenAIServer() as srv:
        srv.queue.extend(
            [
                {"delay": 0.2, "json": _completion("too late")},
                {"delay": 0.2, "json": _completion("too late")},
            ]
        )
        llm = LLMClient(
            _config(
                srv.base_url,
                timeout_s=0.05,
                max_retries=1,
                retry_backoff_s=0.01,
            )
        )
        start = time.monotonic()
        with pytest.raises(LLMTimeoutError, match="timed out"):
            asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
        elapsed = time.monotonic() - start
        assert len(srv.requests) == 2
        assert elapsed < 0.19


def test_streaming_sse_accumulates_content_reasoning_and_usage():
    with MockOpenAIServer() as srv:
        srv.queue.append(
            {
                "sse": [
                    {
                        "model": "deepseek-flash",
                        "choices": [
                            {"index": 0, "delta": {"reasoning_content": "think "}}
                        ],
                    },
                    {
                        "model": "deepseek-flash",
                        "choices": [
                            {"index": 0, "delta": {"content": "hel"}}
                        ],
                    },
                    {
                        "model": "deepseek-flash",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "lo"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 7,
                            "completion_tokens": 11,
                            "total_tokens": 18,
                            "prompt_cache_hit_tokens": 3,
                            "prompt_cache_miss_tokens": 4,
                            "completion_tokens_details": {"reasoning_tokens": 4},
                        },
                    },
                ]
            }
        )
        llm = LLMClient(_config(srv.base_url, thinking=False))
        res = asyncio.run(
            llm.complete(
                [{"role": "user", "content": "hi"}],
                thinking=False,
                stream=True,
            )
        )
        body = srv.requests[0]["body"]
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert res.content == "hello"
        assert res.reasoning_content == "think "
        assert res.usage.prompt_tokens == 7
        assert res.usage.completion_tokens == 11
        assert res.usage.cache_hit_tokens == 3
        assert res.usage.cache_miss_tokens == 4
        assert res.usage.reasoning_tokens == 4
        assert res.raw["stream_chunks"] == 3
