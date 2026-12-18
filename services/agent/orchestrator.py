"""Agent orchestrator: state machine, epoch cancellation, budget ledger, JSONL log."""
from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable

from .epoch import EpochCancelled, EpochManager, EpochToken
from .verifier import VerifyResult

EVENT_TYPES = {
    "run_started",
    "state_changed",
    "observation",
    "plan",
    "action",
    "verify",
    "confirm_requested",
    "confirm_resolved",
    "budget_updated",
    "budget_exceeded",
    "run_paused",
    "run_resumed",
    "run_cancelled",
    "run_done",
    "error",
}


class RunState(str, Enum):
    IDLE = "idle"
    OBSERVING = "observing"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    PAUSED = "paused"
    DONE = "done"


class BudgetExceeded(RuntimeError):
    def __init__(self, kind: str, limit: float, used: float) -> None:
        self.kind = kind
        self.limit = limit
        self.used = used
        super().__init__(f"budget exceeded ({kind}): used {used} > limit {limit}")


@dataclass
class Budget:
    max_steps: int = 20
    max_tokens: int = 100_000
    max_cost_usd: float = 1.0


@dataclass
class BudgetLedger:
    budget: Budget = field(default_factory=Budget)
    steps: int = 0
    tokens: int = 0
    cost_usd: float = 0.0

    def charge(self, *, steps: int = 0, tokens: int = 0, cost_usd: float = 0.0) -> None:
        new_steps = self.steps + steps
        new_tokens = self.tokens + tokens
        new_cost = self.cost_usd + cost_usd
        if new_steps > self.budget.max_steps:
            raise BudgetExceeded("steps", self.budget.max_steps, new_steps)
        if new_tokens > self.budget.max_tokens:
            raise BudgetExceeded("tokens", self.budget.max_tokens, new_tokens)
        if new_cost > self.budget.max_cost_usd + 1e-12:
            raise BudgetExceeded("cost_usd", self.budget.max_cost_usd, new_cost)
        self.steps = new_steps
        self.tokens = new_tokens
        self.cost_usd = new_cost

    def update_limits(
        self,
        *,
        max_steps: int | None = None,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        if max_steps is not None:
            self.budget.max_steps = max_steps
        if max_tokens is not None:
            self.budget.max_tokens = max_tokens
        if max_cost_usd is not None:
            self.budget.max_cost_usd = max_cost_usd

    def snapshot(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "tokens": self.tokens,
            "cost_usd": round(self.cost_usd, 6),
            "max_steps": self.budget.max_steps,
            "max_tokens": self.budget.max_tokens,
            "max_cost_usd": self.budget.max_cost_usd,
        }


class EventLogger:
    """Append-only JSONL event log (also kept in memory)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.events: list[dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def emit(self, run_id: str, epoch: int, type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {type}")
        event = {
            "event_id": uuid.uuid4().hex[:16],
            "run_id": run_id,
            "epoch": epoch,
            "type": type,
            "timestamp_ms": time.time() * 1000.0,
            "payload": _jsonable(payload or {}),
        }
        self.events.append(event)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event


@dataclass
class RunOutcome:
    run_id: str
    status: str  # done | cancelled | paused_budget | error
    state: RunState
    steps: int
    history: list[dict[str, Any]] = field(default_factory=list)
    last_verify: VerifyResult | None = None
    budget: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class Orchestrator:
    """Drives observe -> plan -> execute -> verify with budget and cancellation."""

    def __init__(
        self,
        *,
        observer: Callable[..., Any] | None = None,
        planner: Callable[..., Any] | None = None,
        executor: Callable[..., Any] | None = None,
        verifier: Any = None,
        budget: Budget | None = None,
        event_log_path: str | Path | None = None,
        max_verify_failures: int = 10,
    ) -> None:
        self.observer = observer
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self.ledger = BudgetLedger(budget=budget or Budget())
        self.events = EventLogger(event_log_path)
        self.max_verify_failures = max_verify_failures
        self.epochs = EpochManager()
        self.state: RunState = RunState.IDLE
        self._run_id: str | None = None
        self._token: EpochToken | None = None
        self._active_task: asyncio.Task[RunOutcome] | None = None
        self._paused: dict[str, Any] | None = None
        self._cancel_requested = False

    # ---- state/event helpers ------------------------------------------------
    def _set_state(self, new: RunState, payload: dict[str, Any] | None = None) -> None:
        old = self.state
        if old == new:
            return
        self.state = new
        if self._run_id and self._token:
            self.events.emit(
                self._run_id,
                self._token.epoch,
                "state_changed",
                {"from": old.value, "to": new.value, **(payload or {})},
            )

    def _emit(self, type: str, payload: dict[str, Any] | None = None) -> None:
        if self._run_id and self._token:
            self.events.emit(self._run_id, self._token.epoch, type, payload)

    @staticmethod
    def _check(token: EpochToken) -> None:
        if not token.is_valid():
            raise EpochCancelled(token.run_id, token.epoch)

    @staticmethod
    async def _call(fn: Callable[..., Any] | None, *args: Any, **kwargs: Any) -> Any:
        if fn is None:
            return None
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    @staticmethod
    def _extract_usage(obj: Any) -> dict[str, Any]:
        if isinstance(obj, dict):
            usage = obj.get("usage")
            if isinstance(usage, dict):
                return usage
        return {}

    def _charge_usage(self, usage: dict[str, Any], *, cost_usd: float = 0.0) -> BudgetExceeded | None:
        if not usage and cost_usd == 0.0:
            return None
        tokens = usage.get("tokens")
        if tokens is None:
            tokens = usage.get("total_tokens")
        if tokens is None:
            tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        cost = float(usage.get("cost_usd", cost_usd))
        try:
            self.ledger.charge(tokens=int(tokens), cost_usd=cost)
        except BudgetExceeded as exc:
            return exc
        self._emit("budget_updated", self.ledger.snapshot())
        return None

    # ---- public control -----------------------------------------------------
    async def run(
        self,
        task: str,
        *,
        run_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> RunOutcome:
        if self.state in (RunState.OBSERVING, RunState.PLANNING, RunState.EXECUTING, RunState.VERIFYING):
            raise RuntimeError("orchestrator is already running")
        self._paused = None
        self._cancel_requested = False
        token = self.epochs.start_run(run_id)
        self._run_id = token.run_id
        self._token = token
        self.state = RunState.IDLE
        self._set_state(RunState.IDLE)
        self._emit("run_started", {"task": task, "budget": self.ledger.snapshot()})
        return await self._run_loop(task, token, list(history or []))

    async def resume(
        self,
        *,
        budget: Budget | None = None,
        max_steps: int | None = None,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
    ) -> RunOutcome:
        if self.state != RunState.PAUSED or self._paused is None:
            raise RuntimeError("orchestrator is not paused")
        if budget is not None:
            self.ledger.budget = budget
        self.ledger.update_limits(
            max_steps=max_steps, max_tokens=max_tokens, max_cost_usd=max_cost_usd
        )
        paused = self._paused
        self._paused = None
        self._cancel_requested = False
        token = self.epochs.start_run(self._run_id)
        self._token = token
        self.state = RunState.IDLE
        self._emit("run_resumed", {"budget": self.ledger.snapshot()})
        return await self._run_loop(paused["task"], token, paused["history"])

    def cancel(self, run_id: str | None = None, epoch: int | None = None) -> bool:
        """Cancel active run. If epoch is stale/mismatched, returns False."""
        token = self._token
        if token is None or token.cancelled:
            return False
        if epoch is not None and epoch != token.epoch:
            return False
        ok = self.epochs.cancel(run_id=run_id, epoch=epoch)
        if not ok:
            return False
        self._cancel_requested = True
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
        return True

    # ---- main loop ----------------------------------------------------------
    async def _run_loop(
        self, task: str, token: EpochToken, history: list[dict[str, Any]]
    ) -> RunOutcome:
        self._active_task = asyncio.current_task()
        last_verify: VerifyResult | None = None
        failures = 0
        try:
            while True:
                self._check(token)
                try:
                    self.ledger.charge(steps=1)
                except BudgetExceeded as exc:
                    return self._pause_for_budget(exc, task, history)
                self._emit("budget_updated", self.ledger.snapshot())

                # observing
                self._set_state(RunState.OBSERVING)
                observation = await self._call(self.observer, task, token)
                self._check(token)
                self._emit("observation", {"observation": observation})

                # planning
                self._set_state(RunState.PLANNING)
                plan = await self._call(self.planner, task, observation, history, token)
                self._check(token)
                if plan is None:
                    plan = {"actions": [], "done": True}
                elif isinstance(plan, list):
                    plan = {"actions": plan}
                if not isinstance(plan, dict):
                    raise TypeError(f"planner returned unsupported type: {type(plan)!r}")
                actions = plan.get("actions") or []
                self._emit("plan", {"actions": actions, "done": bool(plan.get("done"))})
                exc = self._charge_usage(self._extract_usage(plan))
                if exc is not None:
                    return self._pause_for_budget(exc, task, history)
                if plan.get("done") or not actions:
                    self._set_state(RunState.DONE)
                    self._emit("run_done", {"reason": "planner_done", "steps": self.ledger.steps})
                    return self._outcome(token.run_id, "done", history, last_verify)

                # executing
                self._set_state(RunState.EXECUTING)
                try:
                    result = await self._call(self.executor, actions, token)
                except EpochCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    self._emit("error", {"phase": "executing", "error": repr(exc)})
                    raise
                self._check(token)
                self._emit("action", {"actions": actions, "result": result})
                exc = self._charge_usage(self._extract_usage(result))
                if exc is not None:
                    return self._pause_for_budget(exc, task, history)

                # verifying
                self._set_state(RunState.VERIFYING)
                verify_result: VerifyResult | None = None
                if self.verifier is not None:
                    verify_result = await self._run_verifier(
                        task, observation, result, token, history
                    )
                    self._check(token)
                    last_verify = verify_result
                    self._emit("verify", verify_result.to_dict())
                    exc = self._charge_usage(verify_result.usage, cost_usd=verify_result.cost_usd)
                    if exc is not None:
                        return self._pause_for_budget(exc, task, history)
                    if verify_result.passed:
                        self._set_state(RunState.DONE)
                        self._emit("run_done", {"reason": "verified", "steps": self.ledger.steps})
                        return self._outcome(token.run_id, "done", history, last_verify)
                    failures += 1
                    if failures >= self.max_verify_failures:
                        self._emit("error", {"phase": "verifying", "error": "too many verify failures"})
                        self._set_state(RunState.PAUSED)
                        self._paused = {"task": task, "history": history}
                        return self._outcome(token.run_id, "paused_budget", history, last_verify)

                history.append(
                    {
                        "step": self.ledger.steps,
                        "observation": _jsonable(observation),
                        "actions": _jsonable(actions),
                        "result": _jsonable(result),
                        "verify": verify_result.to_dict() if verify_result else None,
                    }
                )
        except (EpochCancelled, asyncio.CancelledError):
            self._set_state(RunState.IDLE)
            self._emit("run_cancelled", {"run_id": token.run_id, "epoch": token.epoch})
            self._paused = None
            return self._outcome(token.run_id, "cancelled", history, last_verify)
        except Exception as exc:  # noqa: BLE001
            self._emit("error", {"phase": "run", "error": repr(exc)})
            self._set_state(RunState.IDLE)
            return RunOutcome(
                run_id=token.run_id,
                status="error",
                state=self.state,
                steps=self.ledger.steps,
                history=history,
                last_verify=last_verify,
                budget=self.ledger.snapshot(),
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._active_task = None

    async def _run_verifier(
        self,
        task: str,
        observation: Any,
        result: Any,
        token: EpochToken,
        history: list[dict[str, Any]],
    ) -> VerifyResult:
        verifier = self.verifier
        if hasattr(verifier, "verify"):
            res = await verifier.verify(
                task, observation, result, epoch=token, history=history
            )
        else:
            res = await self._call(verifier, task, observation, result, token, history)
        if isinstance(res, dict):
            res = VerifyResult(
                passed=bool(res.get("pass", res.get("passed", False))),
                reason=str(res.get("reason", "")),
                next_action=res.get("next_action"),
                raw=res,
                usage=res.get("usage", {}) or {},
                cost_usd=float(res.get("cost_usd", 0.0)),
            )
        if not isinstance(res, VerifyResult):
            raise TypeError(f"verifier returned unsupported type: {type(res)!r}")
        return res

    def _pause_for_budget(
        self, exc: BudgetExceeded, task: str, history: list[dict[str, Any]]
    ) -> RunOutcome:
        self._emit(
            "budget_exceeded",
            {"kind": exc.kind, "limit": exc.limit, "used": exc.used, "budget": self.ledger.snapshot()},
        )
        self._set_state(RunState.PAUSED, {"reason": f"budget_{exc.kind}"})
        self._paused = {"task": task, "history": history}
        self._emit("run_paused", {"reason": f"budget_{exc.kind}", "budget": self.ledger.snapshot()})
        return self._outcome(self._run_id or "", "paused_budget", history, None)

    def _outcome(
        self,
        run_id: str,
        status: str,
        history: list[dict[str, Any]],
        last_verify: VerifyResult | None,
    ) -> RunOutcome:
        return RunOutcome(
            run_id=run_id,
            status=status,
            state=self.state,
            steps=self.ledger.steps,
            history=history,
            last_verify=last_verify,
            budget=self.ledger.snapshot(),
        )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return repr(value)
