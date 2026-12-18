"""Assertion registry: file / ax / screenshot / defaults / server."""
from __future__ import annotations

from typing import Any

from .ax import AXAsserter
from .base import AssertionContext, AssertionResult, Asserter
from .defaults import DefaultsAsserter
from .file import FileAsserter
from .screenshot import ScreenshotAsserter
from .server import ServerAsserter

ASSERTERS: dict[str, Asserter] = {
    "file": FileAsserter(),
    "ax": AXAsserter(),
    "screenshot": ScreenshotAsserter(),
    "defaults": DefaultsAsserter(),
    "server": ServerAsserter(),
}


def get_asserter(assertion_type: str) -> Asserter:
    try:
        return ASSERTERS[assertion_type]
    except KeyError as exc:
        raise ValueError(f"unknown assertion type: {assertion_type!r}") from exc


def run_assertion(spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:
    assertion_type = spec.get("type")
    if not assertion_type:
        return AssertionResult("unknown", False, "assertion missing 'type'", spec)
    try:
        asserter = get_asserter(str(assertion_type))
    except ValueError as exc:
        return AssertionResult(str(assertion_type), False, str(exc), spec)
    try:
        return asserter.check(spec, ctx)
    except Exception as exc:  # noqa: BLE001 - assertion failures are data
        return AssertionResult(
            str(assertion_type),
            False,
            f"asserter raised {type(exc).__name__}: {exc}",
            spec,
        )


def run_assertions(
    specs: list[dict[str, Any]], ctx: AssertionContext
) -> list[AssertionResult]:
    return [run_assertion(spec, ctx) for spec in specs]


__all__ = [
    "ASSERTERS",
    "AssertionContext",
    "AssertionResult",
    "Asserter",
    "get_asserter",
    "run_assertion",
    "run_assertions",
]
