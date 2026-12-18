"""Async worker pool: concurrency limit, deadlines, request dedupe, LLM JSON tasks."""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from ..llm import LLMClient, LLMJsonResponse


@dataclass
class WorkerResult:
    ok: bool
    value: Any = None
    error: str | None = None
    key: str | None = None
    attempts: int = 1
    elapsed_s: float = 0.0
    worker_id: str | None = None
    deduped: bool = False
    timed_out: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PoolStats:
    completed: int = 0
    failed: int = 0
    timed_out: int = 0
    deduped: int = 0
    max_concurrency_observed: int = 0


class WorkerPool:
    """Bounded-concurrency pool for sub-agent workers.

    - Semaphore caps concurrent work at max_concurrency.
    - Each task has a deadline (asyncio.wait_for).
    - Requests with the same key share one in-flight task (dedupe).
    - submit_llm runs non-thinking LLM JSON calls with validation/retry.
    """

    def __init__(
        self,
        max_concurrency: int = 4,
        default_deadline_s: float = 10.0,
        llm: LLMClient | None = None,
        cache_completed: bool = False,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.max_concurrency = max_concurrency
        self.default_deadline_s = default_deadline_s
        self.llm = llm
        self.cache_completed = cache_completed
        self.stats = PoolStats()
        self._sem = asyncio.Semaphore(max_concurrency)
        self._inflight: dict[str, asyncio.Task[WorkerResult]] = {}
        self._cache: dict[str, WorkerResult] = {}
        self._active = 0
        self._worker_seq = 0

    @property
    def active(self) -> int:
        return self._active

    @property
    def inflight_keys(self) -> list[str]:
        return list(self._inflight)

    async def submit(
        self,
        fn: Callable[[], Awaitable[Any]],
        *,
        key: str | None = None,
        deadline_s: float | None = None,
        dedupe: bool = True,
        cache: bool | None = None,
    ) -> WorkerResult:
        deadline = self.default_deadline_s if deadline_s is None else deadline_s
        use_cache = self.cache_completed if cache is None else cache

        if key is not None and dedupe:
            cached = self._cache.get(key)
            if cached is not None:
                self.stats.deduped += 1
                return dataclasses.replace(cached, deduped=True)
            existing = self._inflight.get(key)
            if existing is not None:
                self.stats.deduped += 1
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(existing), timeout=deadline
                    )
                    return dataclasses.replace(result, deduped=True)
                except asyncio.TimeoutError:
                    self.stats.timed_out += 1
                    return WorkerResult(
                        ok=False,
                        error="timeout",
                        key=key,
                        deduped=True,
                        timed_out=True,
                        elapsed_s=deadline,
                    )

        task = asyncio.create_task(self._run(fn, key, deadline))
        if key is not None and dedupe:
            self._inflight[key] = task
        try:
            result = await task
        finally:
            if key is not None and self._inflight.get(key) is task:
                self._inflight.pop(key, None)
        if key is not None and use_cache and result.ok:
            self._cache[key] = result
        return result

    async def _run(
        self,
        fn: Callable[[], Awaitable[Any]],
        key: str | None,
        deadline: float,
    ) -> WorkerResult:
        start = time.monotonic()
        async with self._sem:
            self._active += 1
            self._worker_seq += 1
            worker_id = f"w{self._worker_seq}"
            self.stats.max_concurrency_observed = max(
                self.stats.max_concurrency_observed, self._active
            )
            try:
                value = await asyncio.wait_for(fn(), timeout=deadline)
                elapsed = time.monotonic() - start
                self.stats.completed += 1
                return WorkerResult(
                    ok=True,
                    value=value,
                    key=key,
                    elapsed_s=elapsed,
                    worker_id=worker_id,
                )
            except asyncio.TimeoutError:
                elapsed = time.monotonic() - start
                self.stats.timed_out += 1
                self.stats.failed += 1
                return WorkerResult(
                    ok=False,
                    error="timeout",
                    key=key,
                    elapsed_s=elapsed,
                    worker_id=worker_id,
                    timed_out=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker failures are data
                elapsed = time.monotonic() - start
                self.stats.failed += 1
                return WorkerResult(
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    key=key,
                    elapsed_s=elapsed,
                    worker_id=worker_id,
                )
            finally:
                self._active -= 1

    @staticmethod
    def _llm_key(messages: list[dict], model: str, thinking: bool | None) -> str:
        blob = json.dumps(
            {"messages": messages, "model": model, "thinking": thinking},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return "llm:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    async def submit_llm(
        self,
        messages: list[dict],
        *,
        validator: Callable[[dict[str, Any]], Any] | None = None,
        thinking: bool | None = False,
        key: str | None = None,
        deadline_s: float | None = None,
        dedupe: bool = True,
        max_validation_retries: int | None = None,
    ) -> WorkerResult:
        """Run a non-thinking (by default) LLM JSON call inside a worker slot."""
        if self.llm is None:
            raise RuntimeError("WorkerPool has no LLMClient configured")
        llm = self.llm
        dedupe_key = key or self._llm_key(messages, llm.config.model, thinking)

        async def call() -> Any:
            jr: LLMJsonResponse = await llm.complete_json(
                messages,
                validator=validator,
                thinking=thinking,
                max_validation_retries=max_validation_retries,
            )
            return jr

        result = await self.submit(
            call, key=dedupe_key, deadline_s=deadline_s, dedupe=dedupe
        )
        if result.ok and isinstance(result.value, LLMJsonResponse):
            jr = result.value
            result.value = jr.data
            result.attempts = jr.attempts
            result.meta = {
                "model": jr.response.model,
                "usage": jr.response.usage.to_dict(),
                "cost_usd": jr.response.cost_usd,
                "thinking": jr.response.thinking,
                "fake": jr.response.fake,
                "attempts": jr.attempts,
                "elapsed_s": result.elapsed_s,
            }
        return result

    async def close(self) -> None:
        tasks = list(self._inflight.values())
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._inflight.clear()
