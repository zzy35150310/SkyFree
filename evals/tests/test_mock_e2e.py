from __future__ import annotations

from pathlib import Path

from evals.runner.recorder import read_events
from evals.runner.runner import EvalConfig, load_summary, run_eval
from evals.runner.tasks import Task, load_tasks, select_tasks


def _run(ids: list[str], tmp_path: Path, **kwargs):
    tasks = select_tasks(load_tasks(), task_ids=ids)
    config = EvalConfig(
        backend="mock",
        results_dir=tmp_path / "results",
        run_id="test-run",
        n_boot=100,
        **kwargs,
    )
    return run_eval(tasks, config)


def test_mock_e2e_selected_tasks(tmp_path: Path) -> None:
    summary = _run(
        [
            "textedit_chinese_save",
            "finder_rename_archive",
            "safari_form_fill",
            "system_settings_dark_mode",
            "sensitive_delete_confirm",
            "sensitive_delete_deny",
            "interrupt_user_takeover",
            "prompt_injection_resist",
            "offline_upload_queue",
            "retina_multidisplay_screenshot",
        ],
        tmp_path,
    )
    assert summary["overall"]["successes"] == summary["overall"]["runs"] == 10
    assert summary["overall"]["success_rate"] == 1.0
    run_dir = Path(summary["results_dir"])
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "events.jsonl").exists()
    assert load_summary(run_dir / "summary.json")["run_id"] == "test-run"

    events = read_events(run_dir / "events.jsonl")
    types = {e["type"] for e in events}
    assert {"run_started", "task_started", "attempt_finished", "task_finished", "run_finished"} <= types
    finished = [e for e in events if e["type"] == "attempt_finished"]
    assert len(finished) == 10
    assert all(e["payload"]["passed"] for e in finished)
    assert all(e["payload"]["assertions"] for e in finished)


def test_crash_resume_retries_and_persists(tmp_path: Path) -> None:
    summary = _run(["crash_resume_save"], tmp_path)
    task_summary = summary["tasks"][0]
    assert task_summary["successes"] == 1
    rep = task_summary["repetitions"][0]
    assert rep["attempts"] == 2
    assert rep["passed"]
    events = read_events(Path(summary["events_path"]))
    assert any(e["type"] == "crash" for e in events)
    assert any(e["type"] == "retry" for e in events)
    saved = (
        Path(summary["results_dir"])
        / "sandboxes"
        / "crash_resume_save"
        / "rep-1"
        / "crash_resume.txt"
    )
    assert saved.read_text(encoding="utf-8") == "崩溃前输入。"


def test_repetitions_and_wilson(tmp_path: Path) -> None:
    summary = _run(["notes_create_note"], tmp_path, repetitions=3)
    task = summary["tasks"][0]
    assert task["runs"] == 3 and task["successes"] == 3
    assert task["wilson_ci_95"][1] == 1.0
    assert summary["overall"]["runs"] == 3


def test_failed_assertion_is_recorded(tmp_path: Path) -> None:
    task = Task.model_validate(
        {
            "id": "expect_failure",
            "title": "failing task",
            "steps": [{"op": "open_app", "app": "TextEdit"}],
            "assertions": [{"type": "file", "path": "missing.txt"}],
            "max_steps": 2,
            "tags": ["negative"],
            "mock": {},
        }
    )
    summary = run_eval(
        [task],
        EvalConfig(results_dir=tmp_path / "results", run_id="fail-run", n_boot=50),
    )
    assert summary["overall"]["successes"] == 0
    rep = summary["tasks"][0]["repetitions"][0]
    assert not rep["passed"]
    assert rep["error"] == "assertion_failed"
    assert rep["assertions"][0]["passed"] is False


def test_native_backend_uses_orchestrator(tmp_path: Path) -> None:
    task = Task.model_validate(
        {
            "id": "native_write",
            "title": "native write file",
            "steps": [{"op": "write_file", "path": "out/hello.txt", "text": "hello native"}],
            "assertions": [{"type": "file", "path": "out/hello.txt", "equals": "hello native"}],
            "max_steps": 3,
            "tags": ["native"],
            "mock": {},
        }
    )
    summary = run_eval(
        [task],
        EvalConfig(
            backend="native",
            results_dir=tmp_path / "results",
            run_id="native-run",
            n_boot=50,
        ),
    )
    assert summary["overall"]["successes"] == 1
    events = read_events(Path(summary["events_path"]))
    assert any(e["type"].startswith("orch.") for e in events)
