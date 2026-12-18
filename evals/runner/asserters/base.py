"""Assertion base types shared by file/ax/screenshot/defaults/server checkers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class AssertionContext:
    """Everything an asserter needs to run in mock or native mode.

    ``mock`` is a ``MockEnvironment`` (duck-typed) when running mock tasks.
    The injected callables let tests exercise the real implementations without
    touching macOS/network.
    """

    root: Path
    mock: Any = None
    timeout: float = 5.0
    screenshot_provider: Callable[[], Any] | None = None
    ax_query_fn: Callable[[dict[str, Any], float], list[dict[str, Any]]] | None = None
    defaults_runner: Callable[[str, str, float], tuple[int, str, str]] | None = None
    http_getter: Callable[[str, float], tuple[int, str]] | None = None
    display_info_fn: Callable[[], dict[str, Any]] | None = None

    def resolve_path(self, raw: str) -> Path:
        path = Path(raw).expanduser()
        if path.is_absolute():
            return path
        return (Path(self.root) / path).resolve()


@dataclass
class AssertionResult:
    type: str
    passed: bool
    reason: str = ""
    spec: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "passed": self.passed,
            "reason": self.reason,
            "spec": self.spec,
            "details": self.details,
        }


class Asserter:
    type: str = "base"

    def check(self, spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:  # pragma: no cover
        raise NotImplementedError


def coerce_value(actual: Any, expected: Any) -> Any:
    """Coerce actual (often a defaults string) to the expected primitive type."""
    if isinstance(expected, bool):
        if isinstance(actual, bool):
            return actual
        if isinstance(actual, (int, float)):
            return bool(actual)
        text = str(actual).strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
        return actual
    if isinstance(expected, int) and not isinstance(expected, bool):
        try:
            return int(str(actual).strip())
        except (TypeError, ValueError):
            return actual
    if isinstance(expected, float):
        try:
            return float(str(actual).strip())
        except (TypeError, ValueError):
            return actual
    if isinstance(expected, str):
        if isinstance(actual, bool):
            return "true" if actual else "false"
        return str(actual)
    return actual


def values_equal(actual: Any, expected: Any) -> bool:
    return coerce_value(actual, expected) == expected


def format_spec(spec: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in spec.items() if k != "type")
