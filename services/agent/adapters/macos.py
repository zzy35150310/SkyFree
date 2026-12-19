"""macOS screen capture backend backed by the native ``thunder-agentd`` daemon.

The daemon uses ScreenCaptureKit (``capture`` RPC) and requires the Screen
Recording permission.  An optional ``mss`` fallback is provided for machines
where the native daemon is unavailable, but ``mss`` is never a hard dependency.

Reference: the permission/daemon discovery conventions were informed by
OpenSkydive (MIT, Copyright (c) 2026 deongdion) - see ``docs/realscreen.md``.
"""
from __future__ import annotations

import base64
import io
import os
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from .base import BackendError, ScreenBackend
from .native import NativeBackendError, NativeClient

REPO_ROOT = Path(__file__).resolve().parents[3]
BINARY_CANDIDATES = (
    REPO_ROOT / "native" / ".build" / "debug" / "thunder-agentd",
    REPO_ROOT / "native" / ".build" / "release" / "thunder-agentd",
)
ENV_BINARY_KEYS = ("THUNDER_AGENTD_BIN", "THUNDER_AGENTD")

PERMISSION_HINTS = (
    "permission_denied",
    "screen_recording",
    "screen recording",
    "not authorized",
    "not permitted",
    "denied",
)


class MacOSBackendError(BackendError):
    """Raised when the macOS screen capture backend cannot capture."""


def find_agentd_binary(binary: str | Path | None = None) -> Path | None:
    """Locate ``thunder-agentd`` from an explicit path, env vars, or build dirs."""
    if binary:
        candidate = Path(binary).expanduser()
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.resolve()
        except OSError:
            pass
        return None
    candidates: list[Path] = []
    for key in ENV_BINARY_KEYS:
        value = os.environ.get(key)
        if value:
            candidates.append(Path(value))
    candidates.extend(BINARY_CANDIDATES)
    which = shutil.which("thunder-agentd")
    if which:
        candidates.append(Path(which))
    for candidate in candidates:
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.expanduser().resolve()
        except OSError:
            continue
    return None


def _build_hint(binary: str | Path | None = None) -> str:
    tried = str(binary) if binary else ", ".join(str(p) for p in BINARY_CANDIDATES)
    return (
        "thunder-agentd binary not found. Build it with `swift build --package-path native` "
        f"(tried: {tried}) or set THUNDER_AGENTD_BIN to the daemon path."
    )


def _is_permission_error(message: str) -> bool:
    lowered = message.lower()
    return any(hint in lowered for hint in PERMISSION_HINTS)


def _permission_hint() -> str:
    return (
        "Screen Recording permission is required for real screen capture. "
        "Grant it in System Settings -> Privacy & Security -> Screen Recording "
        "for the terminal/host app running thunder-agentd, then restart it."
    )


def available(binary: str | Path | None = None, *, timeout_s: float = 1.5) -> bool:
    """Return True when the daemon binary exists and answers ``ping``."""
    path = find_agentd_binary(binary)
    if path is None:
        return False
    client: NativeClient | None = None
    try:
        client = NativeClient(binary=path, timeout_s=timeout_s, max_restarts=0)
        result = client.ping(timeout_s=timeout_s)
        return bool(result.get("pong", True))
    except Exception:
        return False
    finally:
        if client is not None:
            client.close()


def query_permissions(
    binary: str | Path | None = None,
    *,
    timeout_s: float = 1.5,
    request: bool = False,
) -> dict[str, Any]:
    """Return the daemon permission snapshot (accessibility, screen_recording, ...)."""
    path = find_agentd_binary(binary)
    if path is None:
        raise MacOSBackendError(_build_hint(binary))
    client: NativeClient | None = None
    try:
        client = NativeClient(binary=path, timeout_s=timeout_s, max_restarts=0)
        return client.request("permissions", {"request": bool(request)}, timeout_s=timeout_s)
    except NativeBackendError as exc:
        raise MacOSBackendError(f"failed to query permissions: {exc}") from exc
    finally:
        if client is not None:
            client.close()


class MacOSScreenBackend:
    """``ScreenBackend`` implementation using native daemon ``capture`` RPC."""

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        display: int = 0,
        format: str = "png",
        save_path: str | Path | None = None,
        include_cursor: bool = False,
        timeout_s: float = 15.0,
        client: NativeClient | None = None,
    ) -> None:
        self.display = int(display)
        self.format = str(format)
        self.save_path = Path(save_path).expanduser() if save_path else None
        self.include_cursor = bool(include_cursor)
        self.timeout_s = float(timeout_s)
        self.last_result: dict[str, Any] | None = None
        if client is not None:
            self.client = client
            self._owns_client = False
        else:
            path = find_agentd_binary(binary)
            if path is None:
                raise MacOSBackendError(_build_hint(binary))
            self.client = NativeClient(binary=path, timeout_s=timeout_s, max_restarts=1)
            self._owns_client = True
        self.binary = getattr(self.client, "binary", None)

    @staticmethod
    def available(binary: str | Path | None = None, *, timeout_s: float = 1.5) -> bool:
        return available(binary, timeout_s=timeout_s)

    def permissions(self, *, request: bool = False) -> dict[str, Any]:
        try:
            return self.client.request(
                "permissions", {"request": bool(request)}, timeout_s=self.timeout_s
            )
        except NativeBackendError as exc:
            raise MacOSBackendError(f"failed to query permissions: {exc}") from exc

    def capture(
        self,
        *,
        display: int | None = None,
        save_path: str | Path | None = None,
        include_cursor: bool | None = None,
        include_base64: bool = False,
        format: str | None = None,
    ) -> Image.Image:
        """Capture one frame as a PIL RGB image.

        When ``save_path`` is given the daemon writes the image to disk and the
        saved file is loaded back.  ``include_base64`` additionally populates
        ``last_result["base64"]``.
        """
        disp = self.display if display is None else int(display)
        fmt = str(format or self.format)
        cursor = self.include_cursor if include_cursor is None else bool(include_cursor)
        target = Path(save_path).expanduser() if save_path else self.save_path
        params: dict[str, Any] = {
            "display": disp,
            "format": fmt,
            "include_cursor": cursor,
        }
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            params["path"] = str(target)
        try:
            result = self.client.request("capture", params, timeout_s=self.timeout_s)
        except NativeBackendError as exc:
            message = str(exc)
            if _is_permission_error(message):
                raise MacOSBackendError(
                    f"screen capture permission denied ({message}). {_permission_hint()}"
                ) from exc
            raise MacOSBackendError(f"native capture failed: {message}") from exc

        path_str = result.get("path") or (str(target) if target is not None else None)
        b64 = result.get("base64")
        try:
            if path_str:
                image = Image.open(path_str)
                image.load()
                image = image.convert("RGB")
            elif b64:
                image = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            else:
                raise MacOSBackendError(
                    "capture response contained neither a saved path nor base64 image data"
                )
        except MacOSBackendError:
            raise
        except Exception as exc:
            raise MacOSBackendError(f"failed to decode captured image: {exc}") from exc

        if include_base64 and not b64:
            try:
                if path_str:
                    b64 = base64.b64encode(Path(path_str).read_bytes()).decode("ascii")
                else:
                    buf = io.BytesIO()
                    image.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception as exc:
                raise MacOSBackendError(f"failed to encode captured image: {exc}") from exc

        self.last_result = {
            **result,
            "path": path_str,
            "width": int(result.get("width") or image.width),
            "height": int(result.get("height") or image.height),
            "display": int(result.get("display", disp)),
            "format": fmt,
        }
        if include_base64:
            self.last_result["base64"] = b64
        return image

    def capture_base64(self, **kwargs: Any) -> str:
        """Capture one frame and return its PNG/JPEG bytes encoded as base64."""
        self.capture(include_base64=True, **kwargs)
        assert self.last_result is not None
        b64 = self.last_result.get("base64")
        if not b64:
            raise MacOSBackendError("capture did not return base64 image data")
        return str(b64)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


class MSSScreenBackend:
    """Optional fallback using the third-party ``mss`` package (not required)."""

    def __init__(self, *, monitor: int = 1, save_path: str | Path | None = None) -> None:
        try:
            import mss  # type: ignore  # noqa: F401
        except Exception as exc:
            raise MacOSBackendError(
                "mss fallback unavailable: install `mss` (pip install mss) or build native daemon"
            ) from exc
        self.monitor = int(monitor)
        self.save_path = Path(save_path).expanduser() if save_path else None
        self.last_result: dict[str, Any] | None = None

    def capture(
        self,
        *,
        display: int | None = None,
        save_path: str | Path | None = None,
        include_base64: bool = False,
        **_kwargs: Any,
    ) -> Image.Image:
        import mss  # type: ignore

        monitor_index = self.monitor if display is None else int(display) + 1
        try:
            with mss.mss() as sct:
                monitors = sct.monitors
                if monitor_index >= len(monitors):
                    raise MacOSBackendError(
                        f"monitor index {monitor_index} out of range (have {len(monitors)})"
                    )
                shot = sct.grab(monitors[monitor_index])
                image = Image.frombytes("RGB", shot.size, shot.rgb)
        except MacOSBackendError:
            raise
        except Exception as exc:
            raise MacOSBackendError(f"mss capture failed: {exc}") from exc

        target = Path(save_path).expanduser() if save_path else self.save_path
        path_str: str | None = None
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target)
            path_str = str(target)
        b64: str | None = None
        if include_base64:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self.last_result = {
            "width": image.width,
            "height": image.height,
            "display": display if display is not None else max(0, self.monitor - 1),
            "path": path_str,
            "mime": "image/png",
            "format": "png",
        }
        if include_base64:
            self.last_result["base64"] = b64
        return image

    def close(self) -> None:
        return None


def create_screen_backend(
    binary: str | Path | None = None,
    *,
    prefer: str = "auto",
    **kwargs: Any,
) -> ScreenBackend:
    """Create the best available macOS screen backend.

    ``prefer="auto"`` uses the native daemon when it is present and responsive,
    then falls back to ``mss`` if installed.  ``prefer="native"`` or
    ``prefer="mss"`` force a specific backend.
    """
    if prefer in ("auto", "native"):
        if prefer == "native" or available(binary):
            return MacOSScreenBackend(binary, **kwargs)
    if prefer in ("auto", "mss"):
        try:
            return MSSScreenBackend(
                **{k: v for k, v in kwargs.items() if k in ("monitor", "save_path")}
            )
        except MacOSBackendError:
            if prefer == "mss":
                raise
    raise MacOSBackendError(
        _build_hint(binary) + " The optional `mss` fallback is not installed either."
    )


__all__ = [
    "BINARY_CANDIDATES",
    "ENV_BINARY_KEYS",
    "MSSScreenBackend",
    "MacOSBackendError",
    "MacOSScreenBackend",
    "available",
    "create_screen_backend",
    "find_agentd_binary",
    "query_permissions",
]
