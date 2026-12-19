import asyncio
import json

import pytest

from services.agent.cli import main, parse_budget_arg, run_task
from services.agent.llm import LLMClient, LLMConfig
from services.agent.orchestrator import Budget


def _events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_parse_budget_arg():
    assert parse_budget_arg("steps=3,tokens=500,cost=0.2") == {
        "max_steps": 3,
        "max_tokens": 500,
        "max_cost_usd": 0.2,
    }
    assert parse_budget_arg('{"max_steps": 2, "cost_usd": 0.1}') == {
        "max_steps": 2,
        "max_cost_usd": 0.1,
    }
    assert parse_budget_arg(None) == {}
    with pytest.raises(ValueError):
        parse_budget_arg("bogus=1")


def test_cli_mock_end_to_end_done_and_jsonl(tmp_path):
    log = tmp_path / "events.jsonl"
    summary = asyncio.run(
        run_task(
            "click the button",
            backend="mock",
            provider="fake",
            budget=Budget(max_steps=4, max_tokens=1000, max_cost_usd=1.0),
            event_log_path=log,
            progress=lambda m: None,
            run_id="test-run",
        )
    )
    assert summary["status"] == "done"
    assert summary["state"] == "done"
    assert summary["steps"] == 1
    assert summary["tokens"] > 0
    assert summary["last_verify"]["pass"] is True
    assert log.exists()
    events = _events(log)
    types = [e["type"] for e in events]
    assert types[0] == "run_started"
    for t in ("observation", "plan", "action", "verify", "run_done"):
        assert t in types
    assert all(e["run_id"] == "test-run" for e in events)
    action_ev = next(e for e in events if e["type"] == "action")
    actions = action_ev["payload"]["result"]["actions"]
    assert actions and actions[0]["opcode"] == "click"
    assert actions[0]["motion"]["points"] > 1
    assert actions[0]["result"]["backend"] == "mock"


def test_cli_budget_exceeded_pauses(tmp_path):
    log = tmp_path / "budget.jsonl"
    summary = asyncio.run(
        run_task(
            "never verified",
            backend="mock",
            provider="fake",
            budget=Budget(max_steps=1, max_tokens=100_000, max_cost_usd=1.0),
            event_log_path=log,
            fake_verify_sequence=[False],
            progress=lambda m: None,
        )
    )
    assert summary["status"] == "paused_budget"
    assert summary["state"] == "paused"
    assert summary["steps"] == 1
    events = _events(log)
    types = [e["type"] for e in events]
    assert "budget_exceeded" in types
    assert "run_paused" in types
    exceeded = next(e for e in events if e["type"] == "budget_exceeded")
    assert exceeded["payload"]["kind"] == "steps"


def test_cli_cancel(tmp_path):
    log = tmp_path / "cancel.jsonl"

    async def scenario():
        cancel_event = asyncio.Event()

        async def slow_worker(messages, thinking):
            cancel_event.set()
            await asyncio.sleep(5)
            return {"actions": [], "done": True}

        worker = LLMClient(LLMConfig(fake=True, fake_handler=slow_worker))
        return await run_task(
            "cancel me",
            backend="mock",
            provider="fake",
            budget=Budget(max_steps=3),
            event_log_path=log,
            worker_llm=worker,
            cancel_event=cancel_event,
            progress=lambda m: None,
        )

    summary = asyncio.run(scenario())
    assert summary["status"] == "cancelled"
    assert summary["state"] == "idle"
    types = [e["type"] for e in _events(log)]
    assert "run_cancelled" in types


def test_cli_once_single_step(tmp_path):
    log = tmp_path / "once.jsonl"
    summary = asyncio.run(
        run_task(
            "one step",
            backend="mock",
            provider="fake",
            max_steps=10,
            once=True,
            event_log_path=log,
            fake_verify_sequence=[True],
            progress=lambda m: None,
        )
    )
    assert summary["status"] == "done"
    assert summary["steps"] == 1


def test_cli_main_and_deepseek_missing_key(tmp_path, monkeypatch, capsys):
    log = tmp_path / "main.jsonl"
    rc = main(["run", "--task", "click", "--backend", "mock", "--provider", "fake", "--log", str(log)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[observe]" in out and "[plan]" in out and "[done]" in out

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("SKYFREE_DISABLE_CONFIG", "1")
    rc2 = main(["run", "--task", "click", "--backend", "mock", "--provider", "deepseek", "--log", str(log)])
    assert rc2 == 1
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().err


def test_cli_native_missing_binary_errors(tmp_path):
    log = tmp_path / "native.jsonl"
    rc = main(
        [
            "run", "--task", "click", "--backend", "native", "--provider", "fake",
            "--native-bin", str(tmp_path / "missing-agentd"), "--log", str(log),
        ]
    )
    assert rc == 1
