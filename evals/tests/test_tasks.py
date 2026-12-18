from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.runner.tasks import load_task, load_tasks, select_tasks

REQUIRED = {
    "id",
    "title",
    "description",
    "preconditions",
    "steps",
    "assertions",
    "max_steps",
    "tags",
    "mock",
}


def test_load_all_20_tasks() -> None:
    tasks = load_tasks()
    assert len(tasks) == 20
    assert len({t.id for t in tasks}) == 20
    for task in tasks:
        assert REQUIRED <= set(task.model_dump())
        assert task.description
        assert task.preconditions
        assert task.steps and len(task.steps) <= task.max_steps
        assert task.assertions
        assert task.tags
        assert isinstance(task.mock, dict)


def test_task_categories_covered() -> None:
    tasks = load_tasks()
    tags = {tag for task in tasks for tag in task.tags}
    for expected in (
        "textedit",
        "finder",
        "safari",
        "system-settings",
        "calendar",
        "notes",
        "cross-app",
        "sensitive",
        "interrupt",
        "voice",
        "injection",
        "offline",
        "screenshot",
        "crash",
    ):
        assert expected in tags, f"missing category tag: {expected}"


def test_select_tasks_filters() -> None:
    tasks = load_tasks()
    selected = select_tasks(tasks, task_ids=["textedit_chinese_save"])
    assert [t.id for t in selected] == ["textedit_chinese_save"]
    sensitive = select_tasks(tasks, tags=["sensitive"])
    assert len(sensitive) >= 3
    assert all("sensitive" in t.tags for t in sensitive)
    assert len(select_tasks(tasks, limit=3)) == 3
    with pytest.raises(ValueError):
        select_tasks(tasks, task_ids=["does_not_exist"])


def test_validation_rejects_bad_task(tmp_path: Path) -> None:
    bad = {
        "id": "bad_task",
        "title": "bad",
        "preconditions": [],
        "steps": [{"op": "wait", "ms": 1}, {"op": "wait", "ms": 1}],
        "assertions": [{"type": "file", "path": "x"}],
        "max_steps": 1,
        "tags": ["x"],
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="max_steps"):
        load_task(path)

    missing = dict(bad, max_steps=5)
    missing.pop("assertions")
    path2 = tmp_path / "missing.json"
    path2.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields"):
        load_task(path2)


def test_prompt_includes_preconditions() -> None:
    task = load_tasks()[0]
    prompt = task.prompt
    assert task.title in prompt
    assert "前置条件" in prompt
