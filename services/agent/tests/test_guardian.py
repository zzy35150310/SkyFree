from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from services.agent.epoch import EpochManager
from services.agent.guardian import (
    ActionGate,
    ActionRejected,
    BoundAction,
    Guardian,
    GuardianConfig,
    GuardianContext,
    GuardianDecision,
    cancel_in_flight_on_user_input,
    load_prompt,
)
from services.agent.llm import LLMClient, LLMConfig
from services.agent.policy import ActionRequest, PolicyEngine

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def _fake_llm(handler=None, **cfg_kwargs) -> LLMClient:
    config = LLMConfig(
        provider="deepseek",
        base_url="fake://guardian",
        api_key="",
        model="deepseek-flash",
        fake=True,
        fake_handler=handler,
        **cfg_kwargs,
    )
    return LLMClient(config)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    ["guardian.zh.md", "guardian.en.md", "operator.zh.md", "operator.en.md"],
)
def test_prompt_files_exist_and_cover_core_ideas(name: str):
    text = (PROMPTS_DIR / name).read_text(encoding="utf-8")
    assert len(text) > 300
    lowered = text.lower()
    # Observe -> act, bind to seen frame, user first, review before change, ask when unsure.
    assert ("observe" in lowered) or ("观察" in text)
    assert ("frame" in lowered) or ("帧" in text)
    assert ("user" in lowered) or ("用户" in text)
    assert ("ask" in lowered) or ("询问" in text) or ("确认" in text)
    if name.startswith("guardian"):
        assert "json" in lowered


def test_load_prompt_language_selection():
    zh = load_prompt("guardian", "zh")
    en = load_prompt("guardian", "en")
    assert "安全审查" in zh
    assert "safety reviewer" in en.lower()


# ---------------------------------------------------------------------------
# Guardian: allow / deny / ask
# ---------------------------------------------------------------------------
def test_fake_allow_for_benign_auto_action():
    guardian = Guardian(policy=PolicyEngine(), llm=None)
    verdict = asyncio.run(guardian.review(ActionRequest(action_type="type", text="hello")))
    assert verdict.decision is GuardianDecision.ALLOW
    assert verdict.allowed is True
    assert verdict.source == "fake"
    assert verdict.rule_id == "fake.allow"


def test_fake_deny_for_dangerous_typed_text():
    guardian = Guardian(policy=PolicyEngine(), llm=None)
    verdict = asyncio.run(guardian.review(ActionRequest(action_type="type", text="rm -rf /")))
    assert verdict.decision is GuardianDecision.DENY
    assert verdict.denied is True
    assert verdict.source == "fake"
    assert verdict.rule_id == "fake.dangerous"


def test_fake_ask_for_sensitive_click_target():
    guardian = Guardian(policy=PolicyEngine(), llm=None)
    action = ActionRequest(action_type="click", target={"ax_title": "Send"})
    verdict = asyncio.run(guardian.review(action))
    assert verdict.decision is GuardianDecision.ASK
    assert verdict.needs_confirmation is True
    assert verdict.source == "fake"
    assert verdict.rule_id == "fake.sensitive"


def test_policy_deny_wins_over_guardian():
    guardian = Guardian(policy=PolicyEngine(), llm=None)
    action = ActionRequest(action_type="file.read", path="~/.ssh/id_rsa")
    verdict = asyncio.run(guardian.review(action))
    assert verdict.decision is GuardianDecision.DENY
    assert verdict.source == "policy"
    assert verdict.rule_id == "sensitive.ssh"


def test_policy_confirm_becomes_ask():
    guardian = Guardian(policy=PolicyEngine(), llm=None)
    action = ActionRequest(action_type="send_message", text="hi")
    verdict = asyncio.run(guardian.review(action))
    assert verdict.decision is GuardianDecision.ASK
    assert verdict.source == "policy"
    assert verdict.rule_id == "send.message"
    assert "倒计时" in verdict.explanation


def test_no_api_key_fake_llm_falls_back_to_fake_rules():
    # LLMConfig.is_fake is True without an api key, and no fake_handler is set.
    llm = LLMClient(LLMConfig.preset("deepseek", api_key=""))
    assert llm.fake is True
    guardian = Guardian(policy=PolicyEngine(), llm=llm)
    verdict = asyncio.run(guardian.review(ActionRequest(action_type="type", text="hello")))
    assert verdict.decision is GuardianDecision.ALLOW
    assert verdict.source == "fake"
    assert llm.call_count == 0


# ---------------------------------------------------------------------------
# Guardian + LLM (non-thinking, JSON verdict)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "decision",
    ["allow", "deny", "ask"],
)
def test_llm_verdict_parsed(decision: str):
    calls: list[tuple[list[dict], bool | None]] = []

    def handler(messages, thinking):
        calls.append((messages, thinking))
        return {
            "decision": decision,
            "action": "测试动作",
            "explanation": f"因为 {decision}",
        }

    llm = _fake_llm(handler)
    guardian = Guardian(policy=PolicyEngine(), llm=llm)
    verdict = asyncio.run(
        guardian.review(
            ActionRequest(action_type="type", text="hello"),
            context=GuardianContext(user_requests=("帮我输入 hello",), frame_seq=7, epoch=2),
        )
    )
    assert verdict.decision is GuardianDecision(decision)
    assert verdict.source == "guardian"
    assert len(calls) == 1
    messages, thinking = calls[0]
    assert thinking is False
    assert messages[0]["role"] == "system"
    assert "user_requests" in messages[1]["content"]
    assert "proposed_action" in messages[1]["content"]


def test_policy_deny_short_circuits_llm_call():
    calls = 0

    def handler(messages, thinking):
        nonlocal calls
        calls += 1
        return {"decision": "allow", "action": "x", "explanation": "x"}

    guardian = Guardian(policy=PolicyEngine(), llm=_fake_llm(handler))
    verdict = asyncio.run(
        guardian.review(ActionRequest(action_type="file.read", path="~/.ssh/id_rsa"))
    )
    assert verdict.decision is GuardianDecision.DENY
    assert verdict.source == "policy"
    assert calls == 0


def test_policy_confirm_short_circuits_llm_call():
    calls = 0

    def handler(messages, thinking):
        nonlocal calls
        calls += 1
        return {"decision": "allow", "action": "x", "explanation": "x"}

    guardian = Guardian(policy=PolicyEngine(), llm=_fake_llm(handler))
    verdict = asyncio.run(
        guardian.review(ActionRequest(action_type="send_message", text="hi"))
    )
    assert verdict.decision is GuardianDecision.ASK
    assert verdict.source == "policy"
    assert calls == 0


def test_llm_invalid_verdict_fails_closed():
    def handler(messages, thinking):
        return {"decision": "maybe", "action": "x", "explanation": "?"}

    guardian = Guardian(policy=PolicyEngine(), llm=_fake_llm(handler))
    verdict = asyncio.run(guardian.review(ActionRequest(action_type="type", text="hello")))
    assert verdict.decision is GuardianDecision.DENY
    assert verdict.source == "error"


def test_llm_timeout_fails_closed():
    async def slow_handler(messages, thinking):
        await asyncio.sleep(0.5)
        return {"decision": "allow", "action": "x", "explanation": "slow"}

    guardian = Guardian(
        policy=PolicyEngine(),
        llm=_fake_llm(slow_handler),
        config=GuardianConfig(timeout_s=0.01),
    )
    verdict = asyncio.run(guardian.review(ActionRequest(action_type="type", text="hello")))
    assert verdict.decision is GuardianDecision.DENY
    assert verdict.source == "timeout"
    assert "fail-closed" in verdict.explanation


# ---------------------------------------------------------------------------
# Frame binding / epoch cancellation (OpenSkydive-inspired)
# ---------------------------------------------------------------------------
def test_action_gate_accepts_fresh_bound_action():
    now = [100.0]
    gate = ActionGate(ttl_s=5.0, clock=lambda: now[0])
    gate.observe_frame(3)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=3)
    assert gate.is_valid(bound) is True
    gate.validate(bound)  # does not raise


def test_action_gate_rejects_stale_frame():
    gate = ActionGate(clock=lambda: 100.0)
    gate.observe_frame(3)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=3)
    gate.observe_frame(4)
    with pytest.raises(ActionRejected) as exc:
        gate.validate(bound)
    assert exc.value.reason == "stale_frame"


def test_action_gate_rejects_expired_action():
    now = [100.0]
    gate = ActionGate(ttl_s=2.0, clock=lambda: now[0])
    gate.observe_frame(1)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=1)
    now[0] = 103.0
    with pytest.raises(ActionRejected) as exc:
        gate.validate(bound)
    assert exc.value.reason == "expired"


def test_action_gate_user_input_cancels_in_flight_action():
    now = [100.0]
    gate = ActionGate(ttl_s=10.0, clock=lambda: now[0])
    gate.observe_frame(1)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=1)
    now[0] = 101.0
    gate.note_user_input()
    with pytest.raises(ActionRejected) as exc:
        gate.validate(bound)
    assert exc.value.reason == "user_input"


def test_action_gate_integrates_with_epoch_manager():
    epochs = EpochManager()
    token = epochs.start_run("run-1")
    gate = ActionGate(epochs=epochs, ttl_s=10.0, clock=lambda: 100.0)
    gate.observe_frame(5)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=5)
    assert bound.epoch == token.epoch
    assert gate.is_valid(bound)

    assert cancel_in_flight_on_user_input(epochs) is True
    assert epochs.epoch == token.epoch + 1
    with pytest.raises(ActionRejected) as exc:
        gate.validate(bound)
    assert exc.value.reason == "epoch_cancelled"


def test_action_gate_note_user_input_bumps_epoch():
    epochs = EpochManager()
    token = epochs.start_run("run-2")
    gate = ActionGate(epochs=epochs, ttl_s=10.0, clock=lambda: 100.0)
    gate.observe_frame(1)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=1)
    assert gate.note_user_input() is True
    assert epochs.epoch == token.epoch + 1
    assert gate.current_epoch == epochs.epoch
    assert gate.is_valid(bound) is False


def test_action_gate_without_epochs_bumps_local_epoch():
    gate = ActionGate(ttl_s=10.0, clock=lambda: 100.0)
    gate.observe_frame(1)
    bound = gate.bind(ActionRequest(action_type="click"), frame_seq=1)
    assert gate.note_user_input() is False
    assert gate.current_epoch == 1
    with pytest.raises(ActionRejected) as exc:
        gate.validate(bound)
    assert exc.value.reason == "user_input"


def test_bound_action_is_frozen_dataclass():
    bound = BoundAction(
        action=ActionRequest(action_type="click"),
        frame_seq=1,
        epoch=0,
        created_at=1.0,
    )
    with pytest.raises(Exception):
        bound.frame_seq = 2  # type: ignore[misc]
