import asyncio

import pytest

from services.agent.llm import (
    LLMClient,
    LLMConfig,
    extract_json,
)
from services.agent.workers.pool import WorkerPool


def test_pool_concurrency_limit():
    async def scenario():
        pool = WorkerPool(max_concurrency=2, default_deadline_s=2.0)

        async def work():
            await asyncio.sleep(0.05)
            return "ok"

        results = await asyncio.gather(*[pool.submit(work) for _ in range(6)])
        assert all(r.ok and r.value == "ok" for r in results)
        assert pool.stats.completed == 6
        assert pool.stats.max_concurrency_observed <= 2
        await pool.close()

    asyncio.run(scenario())


def test_pool_deadline_timeout():
    async def scenario():
        pool = WorkerPool(max_concurrency=1, default_deadline_s=1.0)

        async def slow():
            await asyncio.sleep(0.3)
            return "late"

        res = await pool.submit(slow, deadline_s=0.02)
        assert not res.ok
        assert res.timed_out
        assert res.error == "timeout"
        assert pool.stats.timed_out == 1
        await pool.close()

    asyncio.run(scenario())


def test_pool_exception_is_reported():
    async def scenario():
        pool = WorkerPool()

        async def boom():
            raise ValueError("bad")

        res = await pool.submit(boom)
        assert not res.ok
        assert "ValueError: bad" in res.error
        assert pool.stats.failed == 1
        await pool.close()

    asyncio.run(scenario())


def test_pool_dedupe_inflight_and_cache():
    async def scenario():
        pool = WorkerPool(max_concurrency=4)
        calls = 0

        async def work():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return calls

        results = await asyncio.gather(
            *[pool.submit(work, key="same") for _ in range(4)]
        )
        assert calls == 1
        assert all(r.ok and r.value == 1 for r in results)
        assert sum(1 for r in results if r.deduped) == 3
        assert pool.stats.deduped == 3

        # Without cache, sequential same key runs again.
        r2 = await pool.submit(work, key="same")
        assert r2.ok and calls == 2

        # With cache, sequential same key is served from cache.
        r3 = await pool.submit(work, key="same", cache=True)
        assert r3.ok and calls == 3
        r4 = await pool.submit(work, key="same", cache=True)
        assert r4.ok and r4.deduped and calls == 3
        await pool.close()

    asyncio.run(scenario())


def test_pool_llm_json_validation_retry_and_dedupe():
    async def scenario():
        cfg = LLMConfig(
            fake=True,
            model="deepseek-flash",
            fake_responses=[
                "this is not json",
                {"x": 1},
                {"x": 2},
            ],
        )
        llm = LLMClient(cfg)

        def validate(data):
            if not isinstance(data.get("x"), int):
                raise ValueError("x must be int")
            return data

        pool = WorkerPool(max_concurrency=2, llm=llm)
        res = await pool.submit_llm(
            [{"role": "user", "content": "hi"}], validator=validate, thinking=False
        )
        assert res.ok
        assert res.value == {"x": 1}
        assert res.attempts == 2
        assert res.meta["thinking"] is False
        assert res.meta["fake"] is True

        # Dedupe identical LLM requests in flight.
        async def slow_handler(messages, thinking):
            await asyncio.sleep(0.03)
            return {"x": 9}

        llm2 = LLMClient(LLMConfig(fake=True, fake_handler=slow_handler))
        pool2 = WorkerPool(max_concurrency=2, llm=llm2)
        msgs = [{"role": "user", "content": "same"}]
        r = await asyncio.gather(*[pool2.submit_llm(msgs) for _ in range(3)])
        assert all(x.ok and x.value == {"x": 9} for x in r)
        assert llm2.call_count == 1
        assert sum(1 for x in r if x.deduped) == 2
        await pool.close()
        await pool2.close()

    asyncio.run(scenario())


def test_pool_llm_validation_exhausted_returns_error():
    async def scenario():
        llm = LLMClient(
            LLMConfig(fake=True, fake_responses=["bad", "still bad", "nope"], max_retries=1)
        )
        pool = WorkerPool(llm=llm)

        def validate(data):
            raise ValueError("always invalid")

        res = await pool.submit_llm(
            [{"role": "user", "content": "x"}], validator=validate
        )
        assert not res.ok
        assert "JSONValidationError" in res.error
        await pool.close()

    asyncio.run(scenario())


def test_llm_payload_thinking_and_presets():
    client = LLMClient(
        LLMConfig(api_key="k", model="deepseek-v4-pro", thinking=True)
    )
    payload = client.build_payload([{"role": "user", "content": "hi"}], thinking=True, json_mode=True)
    assert payload["model"] == "deepseek-v4-pro"
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["response_format"] == {"type": "json_object"}

    payload_off = client.build_payload([{"role": "user", "content": "hi"}], thinking=False)
    assert payload_off["thinking"] == {"type": "disabled"}

    for provider in ("deepseek", "tongyi", "doubao", "zhipu", "ollama"):
        cfg = LLMConfig.preset(provider, api_key="key", thinking=False)
        assert cfg.provider == provider
        assert cfg.base_url.startswith("http")
        assert cfg.model
    cfg = LLMConfig.preset("deepseek", api_key="", fake=None)
    assert cfg.is_fake
    cfg = LLMConfig.preset("deepseek", api_key="k", thinking=True)
    assert cfg.model == "deepseek-v4-pro"
    assert not cfg.is_fake


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('prefix {"b": 2} suffix') == {"b": 2}
    with pytest.raises(Exception):
        extract_json("no json here")
