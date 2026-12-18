from __future__ import annotations

import json
from pathlib import Path

from evals.runner.replay import replay, replay_l0
from evals.runner.runner import EvalConfig, run_eval
from evals.runner.tasks import Task, load_tasks, select_tasks


def test_replay_l0_and_l1_mock(tmp_path: Path) -> None:
    tasks = select_tasks(
        load_tasks(),
        task_ids=[
            "textedit_chinese_save",
            "calendar_reschedule_event",
            "sensitive_delete_deny",
        ],
    )
    summary = run_eval(
        tasks,
        EvalConfig(
            results_dir=tmp_path / "results",
            run_id="orig",
            n_boot=100,
        ),
    )
    events_path = Path(summary["events_path"])

    l0 = replay_l0(events_path, n_boot=100)
    assert l0["ok"]
    assert l0["attempt_count"] == 3
    assert l0["summary"]["overall"]["successes"] == 3
    assert l0["summary"]["overall"]["success_rate"] == 1.0

    l1 = replay(
        events_path,
        level="L1",
        results_dir=tmp_path / "replay_results",
        run_id="replay-l1",
        n_boot=100,
    )
    assert l1["ok"]
    assert l1["mismatches"] == []
    assert l1["summary"]["overall"]["successes"] == 3


def test_replay_l0_detects_inconsistent_assertions(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    record = {
        "ts": 1.0,
        "type": "attempt_finished",
        "run_id": "r",
        "task_id": "t",
        "repetition": 1,
        "attempt": 1,
        "payload": {
            "passed": True,
            "attempts": 1,
            "latency_ms": 5.0,
            "tokens": 0,
            "cost_usd": 0.0,
            "assertions": [{"type": "file", "passed": False, "reason": "boom"}],
            "error": None,
        },
    }
    events_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    result = replay_l0(events_path, n_boot=10)
    assert not result["ok"]
    assert result["inconsistent"][0]["recorded_passed"] is True


def test_replay_l2_native(tmp_path: Path) -> None:
    task_data = {
        "id": "native_replay_task",
        "title": "native replay task",
        "description": "writes a file using native executor",
        "preconditions": [],
        "steps": [{"op": "write_file", "path": "a.txt", "text": "replay me"}],
        "assertions": [{"type": "file", "path": "a.txt", "equals": "replay me"}],
        "max_steps": 2,
        "tags": ["native"],
        "mock": {},
    }
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "native_replay_task.json").write_text(
        json.dumps(task_data), encoding="utf-8"
    )
    task = Task.model_validate(task_data)
    summary = run_eval(
        [task],
        EvalConfig(
            backend="native",
            results_dir=tmp_path / "results",
            run_id="native-orig",
            n_boot=50,
        ),
    )
    assert summary["overall"]["successes"] == 1
    result = replay(
        summary["events_path"],
        level="L2",
        tasks_dir=tasks_dir,
        results_dir=tmp_path / "replay_results",
        run_id="native-replay",
        n_boot=50,
    )
    assert result["ok"]
    assert result["mismatches"] == []
