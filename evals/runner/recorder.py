"""Append-only JSONL event recorder for eval runs."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterable


class Recorder:
    def __init__(self, path: str | Path, *, truncate: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if truncate:
            self.path.write_text("", encoding="utf-8")
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        run_id: str | None = None,
        task_id: str | None = None,
        repetition: int | None = None,
        attempt: int | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts": time.time(),
            "type": event_type,
            "run_id": run_id,
            "task_id": task_id,
            "repetition": repetition,
            "attempt": attempt,
            "payload": payload or {},
        }
        with self._lock:
            self.events.append(record)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def record_orchestrator_events(
        self,
        events: Iterable[dict[str, Any]],
        *,
        task_id: str,
        repetition: int,
        attempt: int,
    ) -> None:
        for event in events:
            self.emit(
                f"orch.{event.get('type', 'unknown')}",
                {
                    "epoch": event.get("epoch"),
                    "timestamp_ms": event.get("timestamp_ms"),
                    "event_id": event.get("event_id"),
                    "payload": event.get("payload", {}),
                },
                run_id=event.get("run_id"),
                task_id=task_id,
                repetition=repetition,
                attempt=attempt,
            )

    def close(self) -> None:
        return None


def read_events(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"event log not found: {path}")
    events: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
        if not isinstance(record, dict) or "type" not in record:
            raise ValueError(f"malformed event record at {path}:{line_no}")
        events.append(record)
    return events
