"""Eval runner: schedules tasks, runs mock/native backends, records events + summary."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .asserters import AssertionContext, run_assertions
from .mock_env import MockEnvironment, SimulatedCrash
from .recorder import Recorder
from .stats import bootstrap_p50_p90, wilson_ci
from .tasks import Task, load_tasks, select_tasks

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class EvalConfig:
    backend: str = "mock"  # "mock" | "native"
    repetitions: int = 1
    retries: int = 0
    results_dir: Path = DEFAULT_RESULTS_DIR
    run_id: str | None = None
    timeout: float = 5.0
    n_boot: int = 1000
    native_executor: Any = None


class MacOSExecutor:
    """Best-effort native step executor for scripted tasks.

    Ops that require GUI automation (type/hotkey/speech/ax clicks) are
    intentionally unsupported by default; inject a custom executor via
    ``EvalConfig.native_executor`` (implementing ``execute(step) -> dict``) or
    extend this class when wiring a real environment.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, raw: str) -> Path:
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (self.root / path).resolve()

    def execute(self, step: dict[str, Any]) -> dict[str, Any]:
        op = str(step.get("op", "")).lower()
        if op == "write_file":
            path = self._resolve(str(step["path"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(step.get("text", step.get("content", ""))), encoding="utf-8")
            return {"ok": True, "op": op}
        if op == "append_file":
            path = self._resolve(str(step["path"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(str(step.get("text", "")))
            return {"ok": True, "op": op}
        if op == "find_replace":
            path = self._resolve(str(step["path"]))
            text = path.read_text(encoding="utf-8") if path.exists() else ""
            path.write_text(
                text.replace(str(step["find"]), str(step["replace"])), encoding="utf-8"
            )
            return {"ok": True, "op": op}
        if op == "create_folder":
            self._resolve(str(step["path"])).mkdir(parents=True, exist_ok=True)
            return {"ok": True, "op": op}
        if op == "rename_file":
            src = self._resolve(str(step["src"]))
            dst = self._resolve(str(step["dst"]))
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            return {"ok": True, "op": op}
        if op == "move_file":
            src = self._resolve(str(step["src"]))
            dst = self._resolve(str(step["dst"]))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_dir():
                dst = dst / src.name
            shutil.move(str(src), str(dst))
            return {"ok": True, "op": op}
        if op == "delete_file":
            self._resolve(str(step["path"])).unlink(missing_ok=True)
            return {"ok": True, "op": op}
        if op == "open_app":
            subprocess.run(["open", "-a", str(step["app"])], check=False)
            return {"ok": True, "op": op}
        if op == "open_url":
            subprocess.run(["open", str(step["url"])], check=False)
            return {"ok": True, "op": op}
        if op == "wait":
            time.sleep(float(step.get("ms", 0)) / 1000.0)
            return {"ok": True, "op": op}
        if op == "screenshot":
            out = self.root / "screenshots" / "latest.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["screencapture", "-x", "-t", "png", str(out)], check=False)
            return {"ok": True, "op": op, "path": str(out)}
        if op == "set_defaults":
            subprocess.run(
                [
                    "defaults",
                    "write",
                    str(step["domain"]),
                    str(step["key"]),
                    "-string",
                    str(step.get("value", "")),
                ],
                check=False,
            )
            return {"ok": True, "op": op}
        raise NotImplementedError(f"native executor does not support op: {op!r}")


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def _attempt_record(
    task: Task,
    *,
    repetition: int,
    attempts: int,
    passed: bool,
    latency_ms: float,
    assertions: list[dict[str, Any]],
    error: str | None,
    tokens: int = 0,
    cost_usd: float = 0.0,
) -> dict[str, Any]:
    return {
        "task_id": task.id,
        "title": task.title,
        "tags": list(task.tags),
        "repetition": repetition,
        "attempts": attempts,
        "passed": bool(passed),
        "latency_ms": round(float(latency_ms), 3),
        "tokens": int(tokens),
        "cost_usd": round(float(cost_usd), 6),
        "assertions": assertions,
        "error": error,
    }


def _run_mock(
    task: Task,
    sandbox: Path,
    recorder: Recorder,
    config: EvalConfig,
    *,
    run_id: str,
    repetition: int,
) -> dict[str, Any]:
    env = MockEnvironment(sandbox, task.mock)
    max_attempts = 1 + (task.retries if task.retries is not None else config.retries)
    attempts = 0
    passed = False
    error: str | None = None
    assertion_results: list[dict[str, Any]] = []
    start = time.monotonic()

    while True:
        attempts += 1
        recorder.emit(
            "attempt_started",
            {"sandbox": str(sandbox), "completed_steps": env.completed_steps},
            run_id=run_id,
            task_id=task.id,
            repetition=repetition,
            attempt=attempts,
        )
        try:
            steps = task.steps
            for index in range(env.completed_steps, len(steps)):
                step = steps[index]
                result = env.apply(step)
                recorder.emit(
                    "action",
                    {"index": index, "step": step, "result": result},
                    run_id=run_id,
                    task_id=task.id,
                    repetition=repetition,
                    attempt=attempts,
                )
            ctx = AssertionContext(root=sandbox, mock=env, timeout=config.timeout)
            results = run_assertions(task.assertions, ctx)
            assertion_results = [r.to_dict() for r in results]
            recorder.emit(
                "assertions",
                {"results": assertion_results},
                run_id=run_id,
                task_id=task.id,
                repetition=repetition,
                attempt=attempts,
            )
            passed = all(r.passed for r in results)
            error = None if passed else "assertion_failed"
            break
        except SimulatedCrash as exc:
            error = f"simulated_crash: {exc}"
            recorder.emit(
                "crash",
                {"completed_steps": env.completed_steps, "error": str(exc)},
                run_id=run_id,
                task_id=task.id,
                repetition=repetition,
                attempt=attempts,
            )
            if attempts < max_attempts:
                env = MockEnvironment(sandbox, task.mock)
                env.crash_after_steps = None
                env.persist()
                recorder.emit(
                    "retry",
                    {"next_attempt": attempts + 1, "completed_steps": env.completed_steps},
                    run_id=run_id,
                    task_id=task.id,
                    repetition=repetition,
                    attempt=attempts,
                )
                continue
            break
        except Exception as exc:  # noqa: BLE001 - execution failures are eval data
            error = f"{type(exc).__name__}: {exc}"
            recorder.emit(
                "error",
                {"error": error},
                run_id=run_id,
                task_id=task.id,
                repetition=repetition,
                attempt=attempts,
            )
            break

    latency_ms = (time.monotonic() - start) * 1000.0
    record = _attempt_record(
        task,
        repetition=repetition,
        attempts=attempts,
        passed=passed,
        latency_ms=latency_ms,
        assertions=assertion_results,
        error=error,
    )
    recorder.emit(
        "attempt_finished",
        {
            "passed": record["passed"],
            "attempts": record["attempts"],
            "latency_ms": record["latency_ms"],
            "tokens": record["tokens"],
            "cost_usd": record["cost_usd"],
            "assertions": record["assertions"],
            "error": record["error"],
        },
        run_id=run_id,
        task_id=task.id,
        repetition=repetition,
        attempt=attempts,
    )
    return record


async def _run_native_async(
    task: Task,
    sandbox: Path,
    recorder: Recorder,
    config: EvalConfig,
    *,
    run_id: str,
    repetition: int,
    attempt: int,
) -> dict[str, Any]:
    from services.agent.orchestrator import Budget, Orchestrator
    from services.agent.verifier import VerifyResult

    steps = list(task.steps)
    executor_impl = config.native_executor or MacOSExecutor(sandbox)

    async def observer(task_prompt: str, token: Any) -> dict[str, Any]:
        return {"task": task_prompt, "attempt": attempt}

    def planner(
        task_prompt: str, observation: Any, history: list[dict[str, Any]], token: Any
    ) -> dict[str, Any]:
        index = len(history)
        if index >= len(steps):
            return {"actions": [], "done": True}
        return {"actions": [steps[index]], "done": False}

    async def executor(actions: list[dict[str, Any]], token: Any) -> dict[str, Any]:
        results = []
        for action in actions:
            results.append(executor_impl.execute(action))
        return {"results": results}

    async def verifier(
        task_prompt: str,
        observation: Any,
        result: Any,
        *args: Any,
        **kwargs: Any,
    ) -> VerifyResult:
        ctx = AssertionContext(root=sandbox, mock=None, timeout=config.timeout)
        results = run_assertions(task.assertions, ctx)
        raw = [r.to_dict() for r in results]
        return VerifyResult(
            passed=all(r.passed for r in results),
            reason="assertions passed" if all(r.passed for r in results) else "assertion_failed",
            raw={"assertions": raw},
        )

    orch = Orchestrator(
        observer=observer,
        planner=planner,
        executor=executor,
        verifier=verifier,
        budget=Budget(max_steps=task.max_steps + 2),
    )
    outcome = await orch.run(
        task.prompt, run_id=f"{run_id}:{task.id}:{repetition}:{attempt}"
    )
    recorder.record_orchestrator_events(
        orch.events.events,
        task_id=task.id,
        repetition=repetition,
        attempt=attempt,
    )
    assertions: list[dict[str, Any]] = []
    if outcome.last_verify is not None:
        assertions = list(outcome.last_verify.raw.get("assertions", []))
    passed = bool(
        outcome.status == "done"
        and outcome.last_verify is not None
        and outcome.last_verify.passed
    )
    error = None
    if not passed:
        error = outcome.error or (
            outcome.last_verify.reason if outcome.last_verify else outcome.status
        )
    budget = outcome.budget or {}
    return {
        "passed": passed,
        "assertions": assertions,
        "error": error,
        "tokens": int(budget.get("tokens", 0)),
        "cost_usd": float(budget.get("cost_usd", 0.0)),
    }


def _run_native(
    task: Task,
    sandbox: Path,
    recorder: Recorder,
    config: EvalConfig,
    *,
    run_id: str,
    repetition: int,
) -> dict[str, Any]:
    max_attempts = 1 + (task.retries if task.retries is not None else config.retries)
    attempts = 0
    passed = False
    error: str | None = None
    assertion_results: list[dict[str, Any]] = []
    tokens = 0
    cost_usd = 0.0
    start = time.monotonic()

    while True:
        attempts += 1
        recorder.emit(
            "attempt_started",
            {"sandbox": str(sandbox), "backend": "native"},
            run_id=run_id,
            task_id=task.id,
            repetition=repetition,
            attempt=attempts,
        )
        try:
            result = asyncio.run(
                _run_native_async(
                    task,
                    sandbox,
                    recorder,
                    config,
                    run_id=run_id,
                    repetition=repetition,
                    attempt=attempts,
                )
            )
            passed = bool(result["passed"])
            assertion_results = list(result["assertions"])
            error = result["error"]
            tokens = int(result["tokens"])
            cost_usd = float(result["cost_usd"])
            break
        except Exception as exc:  # noqa: BLE001 - execution failures are eval data
            error = f"{type(exc).__name__}: {exc}"
            recorder.emit(
                "error",
                {"error": error},
                run_id=run_id,
                task_id=task.id,
                repetition=repetition,
                attempt=attempts,
            )
            if attempts < max_attempts:
                recorder.emit(
                    "retry",
                    {"next_attempt": attempts + 1},
                    run_id=run_id,
                    task_id=task.id,
                    repetition=repetition,
                    attempt=attempts,
                )
                continue
            break

    latency_ms = (time.monotonic() - start) * 1000.0
    record = _attempt_record(
        task,
        repetition=repetition,
        attempts=attempts,
        passed=passed,
        latency_ms=latency_ms,
        assertions=assertion_results,
        error=error,
        tokens=tokens,
        cost_usd=cost_usd,
    )
    recorder.emit(
        "attempt_finished",
        {
            "passed": record["passed"],
            "attempts": record["attempts"],
            "latency_ms": record["latency_ms"],
            "tokens": record["tokens"],
            "cost_usd": record["cost_usd"],
            "assertions": record["assertions"],
            "error": record["error"],
        },
        run_id=run_id,
        task_id=task.id,
        repetition=repetition,
        attempt=attempts,
    )
    return record


def summarize_attempts(
    attempts: list[dict[str, Any]], *, n_boot: int = 1000
) -> dict[str, Any]:
    """Aggregate attempt records into per-task + overall metrics."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for attempt in attempts:
        by_task.setdefault(str(attempt["task_id"]), []).append(attempt)

    task_summaries: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    total_successes = 0
    total_tokens = 0
    total_cost = 0.0

    for task_id, items in by_task.items():
        n = len(items)
        successes = sum(1 for item in items if item.get("passed"))
        latencies = [float(item.get("latency_ms", 0.0)) for item in items]
        tokens = sum(int(item.get("tokens", 0)) for item in items)
        cost = sum(float(item.get("cost_usd", 0.0)) for item in items)
        lo, hi = wilson_ci(successes, n)
        lat_stats = bootstrap_p50_p90(latencies, n_boot=n_boot)
        first = items[0]
        task_summaries.append(
            {
                "task_id": task_id,
                "title": first.get("title", ""),
                "tags": list(first.get("tags", [])),
                "runs": n,
                "successes": successes,
                "success_rate": round(successes / n, 6) if n else 0.0,
                "wilson_ci_95": [round(lo, 6), round(hi, 6)],
                "latency_ms": {
                    "p50": round(lat_stats["p50"], 3),
                    "p90": round(lat_stats["p90"], 3),
                    "p50_ci": [round(v, 3) for v in lat_stats["p50_ci"]],
                    "p90_ci": [round(v, 3) for v in lat_stats["p90_ci"]],
                    "n": n,
                },
                "tokens": tokens,
                "cost_usd": round(cost, 6),
                "repetitions": [
                    {
                        "repetition": item.get("repetition"),
                        "attempts": item.get("attempts", 1),
                        "passed": bool(item.get("passed")),
                        "latency_ms": item.get("latency_ms", 0.0),
                        "tokens": item.get("tokens", 0),
                        "cost_usd": item.get("cost_usd", 0.0),
                        "assertions": item.get("assertions", []),
                        "error": item.get("error"),
                    }
                    for item in items
                ],
            }
        )
        all_latencies.extend(latencies)
        total_successes += successes
        total_tokens += tokens
        total_cost += cost

    total_runs = len(attempts)
    overall_lo, overall_hi = wilson_ci(total_successes, total_runs)
    overall_lat = bootstrap_p50_p90(all_latencies, n_boot=n_boot)
    return {
        "tasks": task_summaries,
        "overall": {
            "tasks": len(by_task),
            "runs": total_runs,
            "successes": total_successes,
            "success_rate": round(total_successes / total_runs, 6) if total_runs else 0.0,
            "wilson_ci_95": [round(overall_lo, 6), round(overall_hi, 6)],
            "latency_ms": {
                "p50": round(overall_lat["p50"], 3),
                "p90": round(overall_lat["p90"], 3),
                "p50_ci": [round(v, 3) for v in overall_lat["p50_ci"]],
                "p90_ci": [round(v, 3) for v in overall_lat["p90_ci"]],
                "n": total_runs,
            },
            "tokens": total_tokens,
            "cost_usd": round(total_cost, 6),
        },
    }


def run_eval(
    tasks: list[Task],
    config: EvalConfig | None = None,
) -> dict[str, Any]:
    config = config or EvalConfig()
    if config.backend not in ("mock", "native"):
        raise ValueError(f"unknown backend: {config.backend!r}")
    if config.repetitions < 1:
        raise ValueError("repetitions must be >= 1")

    run_id = config.run_id or _new_run_id()
    results_dir = Path(config.results_dir)
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(run_dir / "events.jsonl")
    started_at = datetime.now(timezone.utc).isoformat()
    recorder.emit(
        "run_started",
        {
            "backend": config.backend,
            "repetitions": config.repetitions,
            "retries": config.retries,
            "task_ids": [t.id for t in tasks],
        },
        run_id=run_id,
    )

    attempts: list[dict[str, Any]] = []
    for task in tasks:
        recorder.emit(
            "task_started",
            {"title": task.title, "tags": task.tags, "max_steps": task.max_steps},
            run_id=run_id,
            task_id=task.id,
        )
        task_attempts: list[dict[str, Any]] = []
        for repetition in range(1, config.repetitions + 1):
            sandbox = run_dir / "sandboxes" / task.id / f"rep-{repetition}"
            if sandbox.exists():
                shutil.rmtree(sandbox)
            sandbox.mkdir(parents=True, exist_ok=True)
            if config.backend == "mock":
                record = _run_mock(
                    task,
                    sandbox,
                    recorder,
                    config,
                    run_id=run_id,
                    repetition=repetition,
                )
            else:
                record = _run_native(
                    task,
                    sandbox,
                    recorder,
                    config,
                    run_id=run_id,
                    repetition=repetition,
                )
            attempts.append(record)
            task_attempts.append(record)
        task_summary = summarize_attempts(task_attempts, n_boot=config.n_boot)["tasks"][0]
        recorder.emit(
            "task_finished",
            {
                "runs": task_summary["runs"],
                "successes": task_summary["successes"],
                "success_rate": task_summary["success_rate"],
                "wilson_ci_95": task_summary["wilson_ci_95"],
            },
            run_id=run_id,
            task_id=task.id,
        )

    finished_at = datetime.now(timezone.utc).isoformat()
    metrics = summarize_attempts(attempts, n_boot=config.n_boot)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "backend": config.backend,
        "repetitions": config.repetitions,
        "started_at": started_at,
        "finished_at": finished_at,
        "results_dir": str(run_dir),
        "events_path": str(run_dir / "events.jsonl"),
        "overall": metrics["overall"],
        "tasks": metrics["tasks"],
    }
    recorder.emit("run_finished", metrics["overall"], run_id=run_id)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SkyFree regression eval tasks")
    parser.add_argument("--backend", choices=["mock", "native"], default="mock")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--tasks-dir", default=None)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--task", action="append", default=None, help="task id (repeatable)")
    parser.add_argument("--tag", action="append", default=None, help="filter by tag")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    tasks = load_tasks(args.tasks_dir)
    tasks = select_tasks(tasks, task_ids=args.task, tags=args.tag, limit=args.limit)
    summary = run_eval(
        tasks,
        EvalConfig(
            backend=args.backend,
            repetitions=args.repetitions,
            retries=args.retries,
            results_dir=Path(args.results_dir),
            run_id=args.run_id,
        ),
    )
    overall = summary["overall"]
    print(
        f"run {summary['run_id']} backend={summary['backend']} "
        f"success={overall['successes']}/{overall['runs']} "
        f"rate={overall['success_rate']:.2%} "
        f"wilson95={overall['wilson_ci_95']} "
        f"p50={overall['latency_ms']['p50']:.1f}ms p90={overall['latency_ms']['p90']:.1f}ms "
        f"tokens={overall['tokens']} cost=${overall['cost_usd']:.4f}"
    )
    return 0 if overall["successes"] == overall["runs"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
