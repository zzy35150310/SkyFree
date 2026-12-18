"""Pluggable screen capture and action execution backends."""
from .base import ActionBackend, BackendError, ScreenBackend
from .mock import MockActionBackend, MockScreen
from .native import (
    NativeActionBackend,
    NativeBackendError,
    NativeClient,
    NativeScreenBackend,
)

__all__ = [
    "ActionBackend",
    "BackendError",
    "ScreenBackend",
    "MockActionBackend",
    "MockScreen",
    "NativeActionBackend",
    "NativeBackendError",
    "NativeClient",
    "NativeScreenBackend",
]
