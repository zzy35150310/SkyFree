"""Protocols shared by mock and native screen/action backends."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class BackendError(RuntimeError):
    """Raised when a screen/action backend fails."""


@runtime_checkable
class ScreenBackend(Protocol):
    def capture(self) -> Any:
        """Capture the current screen as a PIL.Image.Image (RGB)."""
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class ActionBackend(Protocol):
    def execute(self, action: dict[str, Any], *, epoch: int | None = None) -> dict[str, Any]:
        """Execute one backend-neutral action dict and return a result dict."""
        ...

    def close(self) -> None:
        ...
