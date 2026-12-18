import asyncio
import json

from services.agent.llm import LLMClient, LLMConfig
from services.agent.orchestrator import Budget, Orchestrator, RunState
from services.agent.verifier import Verifier


def fake_verifier(responses):
    cfg = LLMConfig(fake=True, model="deepseek-v4-pro", thinking=True, fake_responses=list(responses))
    return Verifier(LLMClient(cfg))


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_orchestrator_happy_path_and_jsonl_log(tmp_path):
    async def scenario():
        log = tmp_path / "events.jsonl"
        events_seen = []

        async def observer(task, token):
            return {"frame": 1, "regions": []}

        async def planner(task, obs, history, token):
            return {"actions": [{"code": 516}]}

        async def executor(actions, token):
            events_seen.append(token.epoch)
            return {"ok": True, "usage": {"tokens": 10, "cost_usd": 0.001}}

        orch = Orchestrator(
            observer=observer,
            planner=planner,
            executor=executor,
            verifier=fake_verifier([{"pass": True, "reason": "done", "next_action": None}]),
            budget=Budget(max_steps=5, max_tokens=1000, max_cost_usd=1.0),
            event_log_path=log,
        )
        outcome = await orch.run("click the button")
        assert outcome.status == "done"
        assert outcome.state == RunState.DONE
        assert outcome.steps == 1
        assert outcome.last_verify is not None and outcome.last_verify.passed
        assert events_seen == [1]
        assert outcome.budget["tokens"] >= 10
        assert orch.state == RunState.DONE

        events = read_events(log)
        types = [e["type"] for e in events]
        assert "run_started" in types
        assert "run_done" in types
        assert "verify" in types
        states = [e["payload"]["to"] for e in events if e["type"] == "state_changed"]
        assert states[:5] == ["observing", "planning", "executing", "verifying", "done"]
        for e in events:
            assert {"event_id", "run_id", "epoch", "type", "timestamp_ms", "payload"} <= set(e)

    asyncio.run(scenario())


def test_orchestrator_planner_done():
    async def scenario():
        calls = 0

        async def planner(task, obs, history, token):
            nonlocal calls
            calls += 1
            return {"actions": [], "done": True}

        orch = Orchestrator(planner=planner)
        outcome = await orch.run("nothing to do")
        assert outcome.status == "done"
        assert calls == 1
        assert orch.state == RunState.DONE

    asyncio.run(scenario())


def test_orchestrator_budget_steps_pause_and_resume():
    async def scenario():
        async def planner(task, obs, history, token):
            return {"actions": [{"code": 1}]}

        async def executor(actions, token):
            return {"ok": True}

        verifier = fake_verifier(
            [
                {"pass": False, "reason": "not yet", "next_action": "retry"},
                {"pass": False, "reason": "still not", "next_action": "retry"},
                {"pass": True, "reason": "now done", "next_action": None},
            ]
        )
        orch = Orchestrator(
            planner=planner,
            executor=executor,
            verifier=verifier,
            budget=Budget(max_steps=2, max_tokens=10_000, max_cost_usd=1.0),
        )
        outcome = await orch.run("do thing")
        assert outcome.status == "paused_budget"
        assert outcome.state == RunState.PAUSED
        assert outcome.steps == 2
        assert len(outcome.history) == 2
        assert any(e["type"] == "budget_exceeded" for e in orch.events.events)

        resumed = await orch.resume(max_steps=5)
        assert resumed.status == "done"
        assert resumed.state == RunState.DONE
        assert resumed.steps == 3
        assert any(e["type"] == "run_resumed" for e in orch.events.events)

    asyncio.run(scenario())


def test_orchestrator_budget_tokens_and_cost_pause():
    async def scenario():
        async def planner(task, obs, history, token):
            return {"actions": [{"code": 1}]}

        async def executor(actions, token):
            return {"ok": True, "usage": {"tokens": 60, "cost_usd": 0.0}}

        orch = Orchestrator(
            planner=planner,
            executor=executor,
            budget=Budget(max_steps=10, max_tokens=100, max_cost_usd=1.0),
        )
        outcome = await orch.run("t")
        assert outcome.status == "paused_budget"
        assert outcome.state == RunState.PAUSED
        assert outcome.budget["tokens"] == 60

        async def executor_cost(actions, token):
            return {"ok": True, "usage": {"tokens": 1, "cost_usd": 0.6}}

        orch2 = Orchestrator(
            planner=planner,
            executor=executor_cost,
            budget=Budget(max_steps=10, max_tokens=1000, max_cost_usd=1.0),
        )
        outcome2 = await orch2.run("t")
        assert outcome2.status == "paused_budget"
        assert outcome2.budget["cost_usd"] == 0.6
        exceeded = [e for e in orch2.events.events if e["type"] == "budget_exceeded"]
        assert exceeded[-1]["payload"]["kind"] == "cost_usd"

    asyncio.run(scenario())


def test_orchestrator_cancel_with_run_id_and_epoch():
    async def scenario():
        started = asyncio.Event()

        async def planner(task, obs, history, token):
            started.set()
            await asyncio.sleep(10)
            return {"actions": []}

        orch = Orchestrator(planner=planner, budget=Budget(max_steps=5))
        task = asyncio.create_task(orch.run("long task", run_id="run-abc"))
        await started.wait()
        assert orch.state == RunState.PLANNING

        # Wrong epoch and wrong run id are rejected.
        assert orch.cancel(run_id="run-abc", epoch=999) is False
        assert orch.cancel(run_id="other", epoch=1) is False
        # Correct run id + epoch cancels.
        assert orch.cancel(run_id="run-abc", epoch=1) is True
        outcome = await task
        assert outcome.status == "cancelled"
        assert outcome.state == RunState.IDLE
        assert orch.state == RunState.IDLE
        assert any(e["type"] == "run_cancelled" for e in orch.events.events)
        # Stale epoch cannot cancel again.
        assert orch.cancel(run_id="run-abc", epoch=1) is False

    asyncio.run(scenario())
