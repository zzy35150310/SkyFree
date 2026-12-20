"""Task definitions and loader for the SkyFree regression eval suite."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"

REQUIRED_TASK_FIELDS = {
    "id",
    "title",
    "preconditions",
    "steps",
    "assertions",
    "max_steps",
    "tags",
}


class Task(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    preconditions: list[str] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(min_length=1)
    assertions: list[dict[str, Any]] = Field(min_length=1)
    max_steps: int = Field(ge=1)
    tags: list[str] = Field(default_factory=list)
    retries: int | None = Field(default=None, ge=0)
    mock: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _id_slug(cls, value: str) -> str:
        if any(ch.isspace() for ch in value):
            raise ValueError("task id must not contain whitespace")
        return value

    @field_validator("tags")
    @classmethod
    def _tags_non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("task must have at least one tag")
        return value

    @property
    def prompt(self) -> str:
        parts = [self.title]
        if self.description:
            parts.append(self.description)
        if self.preconditions:
            parts.append("前置条件: " + "; ".join(self.preconditions))
        return "\n".join(parts)


def _load_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                f"cannot load {path.name}: PyYAML is not installed; use JSON tasks"
            ) from exc
        return yaml.safe_load(text)
    raise ValueError(f"unsupported task file extension: {path.name}")


def load_task(path: str | Path) -> Task:
    path = Path(path)
    data = _load_file(path)
    if not isinstance(data, dict):
        raise ValueError(f"task file must contain an object: {path}")
    missing = REQUIRED_TASK_FIELDS - set(data)
    if missing:
        raise ValueError(f"{path.name} missing required fields: {sorted(missing)}")
    task = Task.model_validate(data)
    if len(task.steps) > task.max_steps:
        raise ValueError(
            f"{task.id}: max_steps={task.max_steps} is smaller than steps={len(task.steps)}"
        )
    return task


def load_tasks(tasks_dir: str | Path | None = None) -> list[Task]:
    root = Path(tasks_dir) if tasks_dir is not None else DEFAULT_TASKS_DIR
    if not root.exists():
        raise FileNotFoundError(f"tasks directory not found: {root}")
    files = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in (".json", ".yaml", ".yml")
    )
    tasks: list[Task] = []
    seen: set[str] = set()
    for path in files:
        task = load_task(path)
        if task.id in seen:
            raise ValueError(f"duplicate task id: {task.id}")
        seen.add(task.id)
        tasks.append(task)
    return tasks


def select_tasks(
    tasks: list[Task],
    *,
    task_ids: list[str] | None = None,
    tags: list[str] | None = None,
    limit: int | None = None,
) -> list[Task]:
    selected = tasks
    if task_ids:
        wanted = set(task_ids)
        selected = [t for t in selected if t.id in wanted]
        missing = wanted - {t.id for t in selected}
        if missing:
            raise ValueError(f"unknown task id(s): {sorted(missing)}")
    if tags:
        wanted_tags = set(tags)
        selected = [t for t in selected if wanted_tags & set(t.tags)]
    if limit is not None:
        selected = selected[:limit]
    return selected
