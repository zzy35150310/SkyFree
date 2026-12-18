import asyncio

import pytest

from services.agent.epoch import EpochCancelled, EpochToken
from services.agent.llm import LLMClient, LLMConfig
from services.agent.verifier import VerificationError, Verifier


def make_llm(responses=None, handler=None, max_retries=2):
    cfg = LLMConfig(
        fake=True,
        model="deepseek-v4-pro",
        thinking=True,
        fake_responses=list(responses or []),
        fake_handler=handler,
        max_retries=max_retries,
    )
    return LLMClient(cfg)


def test_verify_pass_uses_thinking_mode():
    seen = {}

    def handler(messages, thinking):
        seen["thinking"] = thinking
        seen["messages"] = messages
        return {"pass": True, "reason": "target reached", "next_action": None}

    v = Verifier(make_llm(handler=handler))
    res = asyncio.run(v.verify("open settings", {"frame": 1}, {"ok": True}))
    assert res.passed is True
    assert res.reason == "target reached"
    assert res.next_action is None
    assert seen["thinking"] is True
    assert "open settings" in seen["messages"][1]["content"]


def test_verify_retries_invalid_output():
    llm = make_llm(
        responses=[
            "not json",
            {"pass": False, "reason": "not yet", "next_action": {"code": 516}},
        ]
    )
    v = Verifier(llm)
    res = asyncio.run(v.verify("task", {}, {}))
    assert res.passed is False
    assert res.reason == "not yet"
    assert res.next_action == {"code": 516}
    assert res.attempts == 2
    assert llm.call_count == 2


def test_verify_exhausted_raises():
    llm = make_llm(responses=["bad", "bad", "bad"], max_retries=2)
    v = Verifier(llm)
    with pytest.raises(VerificationError):
        asyncio.run(v.verify("task", {}, {}))


def test_verify_epoch_cancel_before_and_during():
    v = Verifier(make_llm(responses=[{"pass": True, "reason": "ok"}]))
    token = EpochToken(run_id="r1", epoch=1)
    token.cancel()
    with pytest.raises(EpochCancelled):
        asyncio.run(v.verify("t", {}, {}, epoch=token))

    token2 = EpochToken(run_id="r1", epoch=2)

    def handler(messages, thinking):
        token2.cancel()
        return {"pass": True, "reason": "ok"}

    v2 = Verifier(make_llm(handler=handler))
    with pytest.raises(EpochCancelled):
        asyncio.run(v2.verify("t", {}, {}, epoch=token2))

    res = asyncio.run(v2.verify_safe("t", {}, {}, epoch=token2))
    assert res.cancelled and res.skipped and not res.passed


def test_shadow_verify_and_drain():
    async def scenario():
        v = Verifier(make_llm(responses=[{"pass": True, "reason": "shadow ok"}]))
        got = []
        task = v.shadow_verify("task", {}, {}, callback=lambda r: got.append(r))
        assert v.shadow_count == 1
        results = await v.drain()
        await task
        assert len(results) == 1 and results[0].passed
        assert len(got) == 1 and got[0].passed
        assert v.shadow_count == 0

        token = EpochToken("r", 1)
        token.cancel()
        t2 = v.shadow_verify("task", {}, {}, epoch=token)
        r2 = await t2
        assert r2.skipped and r2.cancelled

    asyncio.run(scenario())
