"""Replay interfaces for recorded eval runs.

Levels:
- L0 (events): read events.jsonl, verify recorded assertions, recompute stats.
- L1 (mock): re-run the recorded tasks against the deterministic mock backend
  and compare per-(task, repetition) pass outcomes.
- L2 (native): same as L1 but against the native backend.
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from .recorder import read_events
from .runner import (
    DEFAULT_RESULTS_DIR,
    EvalConfig,
    run_eval,
    summarize_attempts,
)
from .tasks import load_tasks, select_tasks


def _attempts_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    task_meta: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("type") == "task_started" and event.get("task_id"):
            payload = event.get("payload") or {}
            task_meta[str(event["task_id"])] = {
                "title": payload.get("title", ""),
                "tags": payload.get("tags", []),
            }
    attempts: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") != "attempt_finished":
            continue
        payload = event.get("payload") or {}
        task_id = str(event.get("task_id") or "")
        meta = task_meta.get(task_id, {})
        attempts.append(
            {
                "task_id": task_id,
                "title": meta.get("title", ""),
                "tags": list(meta.get("tags", [])),
                "repetition": event.get("repetition"),
                "attempts": payload.get("attempts", event.get("attempt", 1)),
                "passed": bool(payload.get("passed")),
                "latency_ms": float(payload.get("latency_ms", 0.0)),
                "tokens": int(payload.get("tokens", 0)),
                "cost_usd": float(payload.get("cost_usd", 0.0)),
                "assertions": list(payload.get("assertions", [])),
                "error": payload.get("error"),
            }
        )
    return attempts


def replay_l0(events_path: str | Path, *, n_boot: int = 1000) -> dict[str, Any]:
    """L0: event-only replay — verify assertion records and recompute stats."""
    events = read_events(events_path)
    attempts = _attempts_from_events(events)
    inconsistent: list[dict[str, Any]] = []
    for attempt in attempts:
        assertions = attempt["assertions"]
        if assertions:
            derived = all(bool(a.get("passed")) for a in assertions)
            if derived != attempt["passed"]:
                inconsistent.append(
                    {
                        "task_id": attempt["task_id"],
                        "repetition": attempt["repetition"],
                        "recorded_passed": attempt["passed"],
                        "derived_passed": derived,
                    }
                )
    summary = summarize_attempts(attempts, n_boot=n_boot)
    return {
        "level": "L0",
        "events_path": str(events_path),
        "event_count": len(events),
        "attempt_count": len(attempts),
        "summary": summary,
        "inconsistent": inconsistent,
        "ok": not inconsistent,
    }


def _latest_outcomes(events: list[dict[str, Any]]) -> dict[tuple[str, int], bool]:
    outcomes: dict[tuple[str, int], bool] = {}
    for event in events:
        if event.get("type") != "attempt_finished":
            continue
        key = (str(event.get("task_id") or ""), int(event.get("repetition") or 0))
        outcomes[key] = bool((event.get("payload") or {}).get("passed"))
    return outcomes


def _summary_outcomes(summary: dict[str, Any]) -> dict[tuple[str, int], bool]:
    outcomes: dict[tuple[str, int], bool] = {}
    for task in summary.get("tasks", []):
        for rep in task.get("repetitions", []):
            key = (str(task["task_id"]), int(rep.get("repetition") or 0))
            outcomes[key] = bool(rep.get("passed"))
    return outcomes


def replay(
    events_path: str | Path,
    level: str = "L0",
    *,
    tasks_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    run_id: str | None = None,
    n_boot: int = 1000,
) -> dict[str, Any]:
    level = level.upper()
    if level == "L0":
        return replay_l0(events_path, n_boot=n_boot)
    if level not in ("L1", "L2"):
        raise ValueError(f"unknown replay level: {level!r}")

    events = read_events(events_path)
    original = _latest_outcomes(events)
    if not original:
        return {
            "level": level,
            "events_path": str(events_path),
            "ok": True,
            "mismatches": [],
            "summary": None,
            "note": "no attempt_finished events to replay",
        }
    task_ids: list[str] = []
    for task_id, _rep in original:
        if task_id and task_id not in task_ids:
            task_ids.append(task_id)
    repetitions = max(rep for _task, rep in original)

    tasks = load_tasks(tasks_dir)
    tasks = select_tasks(tasks, task_ids=task_ids)
    backend = "mock" if level == "L1" else "native"
    if results_dir is None:
        events_parent = Path(events_path).resolve().parent
        results_dir = events_parent.parent if events_parent.name else DEFAULT_RESULTS_DIR
    replay_run_id = run_id or f"{Path(events_path).resolve().parent.name}-replay-{level.lower()}-{uuid.uuid4().hex[:6]}"
    summary = run_eval(
        tasks,
        EvalConfig(
            backend=backend,
            repetitions=repetitions,
            results_dir=Path(results_dir),
            run_id=replay_run_id,
            n_boot=n_boot,
        ),
    )
    replayed = _summary_outcomes(summary)
    mismatches: list[dict[str, Any]] = []
    for key, expected in sorted(original.items()):
        actual = replayed.get(key)
        if actual != expected:
            mismatches.append(
                {
                    "task_id": key[0],
                    "repetition": key[1],
                    "original_passed": expected,
                    "replayed_passed": actual,
                }
            )
    return {
        "level": level,
        "events_path": str(events_path),
        "original_outcomes": {
            f"{task_id}#{rep}": passed for (task_id, rep), passed in original.items()
        },
        "summary": summary,
        "mismatches": mismatches,
        "ok": not mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay a recorded SkyFree eval run")
    parser.add_argument("--level", choices=["L0", "L1", "L2"], default="L0")
    parser.add_argument("--events", required=True, help="path to events.jsonl")
    parser.add_argument("--tasks-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--json", action="store_true", help="print full JSON result")
    args = parser.parse_args(argv)
    result = replay(
        args.events,
        level=args.level,
        tasks_dir=args.tasks_dir,
        results_dir=args.results_dir,
        run_id=args.run_id,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        summary = result.get("summary") or {}
        overall = summary.get("overall", {})
        print(
            f"replay {result['level']} ok={result['ok']} "
            f"success={overall.get('successes', '-')}/{overall.get('runs', '-')} "
            f"mismatches={len(result.get('mismatches', []))}"
        )
    return 0 if result.get("ok", False) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
