"""Real macOS action executor backed by the native ``thunder-agentd`` daemon.

Actions are translated into the daemon's ``exec`` JSONL protocol, with
permission preflight, epoch-based cancellation, timeout recovery and
structured (non-throwing) error results.

Portions of the design are inspired by OpenSkydive
(https://github.com/openskydive/openskydive, MIT License), in particular
epoch/stale-work rejection, synthetic-event tagging and macOS TCC permission
handling. This file is an independent implementation for SkyFree.

Copyright (c) OpenSkydive contributors, MIT License.
"""
from __future__ import annotations

import json
import os
import queue
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .base import BackendError

DEFAULT_BINARY = "thunder-agentd"

PERMISSION_HINTS: dict[str, dict[str, str]] = {
    "accessibility": {
        "name": "辅助功能",
        "url": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "hint": "系统设置 → 隐私与安全性 → 辅助功能，勾选运行 thunder-agentd 的终端/应用",
    },
    "post_events": {
        "name": "发送事件（辅助功能）",
        "url": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "hint": "系统设置 → 隐私与安全性 → 辅助功能，允许 thunder-agentd 发送点击/键盘事件",
    },
    "input_monitoring": {
        "name": "输入监控",
        "url": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
        "hint": "系统设置 → 隐私与安全性 → 输入监控，允许监听用户输入以支持接管/热键",
    },
    "screen_recording": {
        "name": "屏幕录制",
        "url": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        "hint": "系统设置 → 隐私与安全性 → 屏幕录制，允许抓取屏幕帧",
    },
    "microphone": {
        "name": "麦克风",
        "url": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
        "hint": "系统设置 → 隐私与安全性 → 麦克风，允许语音指令（可选）",
    },
}

# Unified action -> permissions required before sending it to the daemon.
# The daemon does not preflight CGEvent posting; without these grants events
# are silently dropped by macOS, so we fail fast with a structured error.
ACTION_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "move": ("accessibility", "post_events"),
    "move_path": ("accessibility", "post_events"),
    "click": ("accessibility", "post_events"),
    "double_click": ("accessibility", "post_events"),
    "right_click": ("accessibility", "post_events"),
    "drag": ("accessibility", "post_events"),
    "type": ("accessibility", "post_events"),
    "key": ("accessibility", "post_events"),
    "hotkey": ("accessibility", "post_events"),
    "scroll": ("accessibility", "post_events"),
    "open_app": (),
    "ax_press": ("accessibility",),
    "ax_set_value": ("accessibility",),
    "wait": (),
}


class MacOSExecError(BackendError):
    """Base error with a machine-readable ``code`` and optional ``details``."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}


class MacOSDaemonUnavailable(MacOSExecError):
    pass


class MacOSDaemonTimeout(MacOSExecError):
    pass


class MacOSRPCError(MacOSExecError):
    pass


class ActionMappingError(ValueError):
    """Raised when a unified action dict is malformed or unsupported."""


def resolve_daemon_binary(binary: str | Path | None = None) -> Path:
    """Locate ``thunder-agentd`` via arg, env, PATH, or the repo build dir."""
    if binary:
        path = Path(binary).expanduser()
        if path.exists():
            return path
        raise MacOSDaemonUnavailable(
            "daemon_unavailable", f"thunder-agentd binary not found: {path}"
        )
    candidates: list[str | Path] = []
    for env_key in ("THUNDER_AGENTD_BIN", "THUNDER_AGENTD"):
        env = os.environ.get(env_key)
        if env:
            candidates.append(env)
    which = shutil.which(DEFAULT_BINARY)
    if which:
        candidates.append(which)
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "native" / ".build" / "debug" / DEFAULT_BINARY)
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return path
    raise MacOSDaemonUnavailable(
        "daemon_unavailable",
        "thunder-agentd not found. Build native/ (swift build) or pass "
        "--native-bin / set THUNDER_AGENTD.",
    )


class MacOSDaemonClient:
    """JSONL RPC client for ``thunder-agentd`` with restart-on-failure."""

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        timeout_s: float = 10.0,
        max_restarts: int = 2,
    ) -> None:
        path = resolve_daemon_binary(binary)
        self.binary = str(path)
        self.timeout_s = timeout_s
        self.max_restarts = max_restarts
        self.restarts = 0
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._seq = 0
        self._lock = threading.RLock()

    def _start(self) -> None:
        try:
            args_extra = shlex.split(os.environ.get("THUNDER_AGENTD_ARGS", ""))
            if not args_extra and Path(self.binary).name == "SkyFree":
                args_extra = ["--daemon"]
            self._proc = subprocess.Popen(
                [self.binary, *args_extra],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise MacOSDaemonUnavailable(
                "daemon_unavailable", f"failed to start thunder-agentd: {exc}"
            ) from exc
        lines: queue.Queue[str | None] = queue.Queue()
        self._lines = lines
        proc = self._proc

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    lines.put(line)
            except Exception:  # pragma: no cover - stream closed
                pass
            finally:
                lines.put(None)

        self._reader = threading.Thread(target=_pump, daemon=True)
        self._reader.start()

    def _kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=0.5)
        except Exception:
            pass

    def _restart(self, reason: str) -> None:
        if self.restarts >= self.max_restarts:
            raise MacOSDaemonUnavailable(
                "daemon_unavailable",
                f"thunder-agentd unavailable after {self.restarts} restart(s): {reason}",
            )
        self.restarts += 1
        self._kill()
        self._start()

    def _ensure_started(self) -> None:
        if self._proc is None:
            self._start()
        elif self._proc.poll() is not None:
            self._restart(f"process exited with {self._proc.returncode}")

    def request(
        self,
        type: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        retry_write: bool = True,
    ) -> dict[str, Any]:
        timeout = self.timeout_s if timeout_s is None else timeout_s
        with self._lock:
            for attempt in range(2 if retry_write else 1):
                try:
                    self._ensure_started()
                except MacOSExecError:
                    raise
                self._seq += 1
                req_id = f"m{self._seq}"
                payload: dict[str, Any] = {"id": req_id, "type": type}
                if params is not None:
                    payload["params"] = params
                line = json.dumps(payload, ensure_ascii=False)
                try:
                    assert self._proc is not None and self._proc.stdin is not None
                    self._proc.stdin.write(line + "\n")
                    self._proc.stdin.flush()
                except Exception as exc:
                    if attempt == 0:
                        self._restart(f"write failed: {exc}")
                        continue
                    raise MacOSDaemonUnavailable(
                        "daemon_unavailable", f"failed to write request: {exc}"
                    ) from exc
                deadline = time.monotonic() + timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        restarted = False
                        if self.restarts < self.max_restarts:
                            self._restart(f"request {type!r} timed out after {timeout}s")
                            restarted = True
                        raise MacOSDaemonTimeout(
                            "timeout",
                            f"request {type!r} timed out after {timeout}s",
                            {"restarted": restarted, "restarts": self.restarts},
                        )
                    try:
                        raw = self._lines.get(timeout=remaining)
                    except queue.Empty:
                        continue
                    if raw is None:
                        if self.restarts < self.max_restarts:
                            self._restart("daemon closed stdout")
                        raise MacOSDaemonUnavailable(
                            "daemon_unavailable",
                            f"thunder-agentd closed stdout during {type!r}",
                            {"restarts": self.restarts},
                        )
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("type") == "event":
                        continue
                    if msg.get("id") != req_id:
                        continue
                    if not msg.get("ok", False):
                        err = msg.get("error") or {}
                        raise MacOSRPCError(
                            str(err.get("code", "rpc_error")),
                            str(err.get("message", "unknown error")),
                            {"details": err.get("details")},
                        )
                    result = msg.get("result")
                    return result if isinstance(result, dict) else {"value": result}
            raise MacOSDaemonUnavailable("daemon_unavailable", f"request {type!r} failed")

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"id": "shutdown", "type": "shutdown"}) + "\n")
                    proc.stdin.flush()
                except Exception:
                    pass
            self._kill()


def _require_number(action: dict[str, Any], key: str) -> float:
    value = action.get(key)
    if value is None:
        raise ActionMappingError(f"missing required field '{key}'")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionMappingError(f"field '{key}' must be a number")
    return float(value)


def _optional_number(action: dict[str, Any], key: str, default: float) -> float:
    value = action.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionMappingError(f"field '{key}' must be a number")
    return float(value)


def _optional_int(action: dict[str, Any], key: str, default: int) -> int:
    value = action.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionMappingError(f"field '{key}' must be an integer")
    if int(value) != value:
        raise ActionMappingError(f"field '{key}' must be an integer")
    return int(value)


def _normalize_modifiers(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [part for part in value.replace("+", ",").replace(" ", ",").split(",") if part]
    raise ActionMappingError("field 'modifiers' must be a list or string")


def to_native_action(action: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Translate a unified action dict to the daemon's ``Action.parse`` schema.

    Returns ``(native_action, normalized_type)``.
    """
    if not isinstance(action, dict):
        raise ActionMappingError("action must be an object")
    raw_type = action.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise ActionMappingError("missing required field 'type'")
    kind = raw_type.strip().lower()

    if kind == "click":
        button = str(action.get("button", "left")).lower()
        if button not in ("left", "right", "middle"):
            raise ActionMappingError(f"unsupported mouse button {button!r}")
        clicks = _optional_int(action, "clicks", 1)
        if clicks < 1:
            raise ActionMappingError("field 'clicks' must be >= 1")
        return (
            {
                "type": "click",
                "x": _require_number(action, "x"),
                "y": _require_number(action, "y"),
                "button": button,
                "clicks": clicks,
            },
            kind,
        )
    if kind == "double_click":
        return (
            {"type": "double_click", "x": _require_number(action, "x"), "y": _require_number(action, "y")},
            kind,
        )
    if kind == "right_click":
        return (
            {"type": "right_click", "x": _require_number(action, "x"), "y": _require_number(action, "y")},
            kind,
        )
    if kind == "drag":
        start = action.get("start")
        end = action.get("end")
        if isinstance(start, dict) and isinstance(end, dict):
            from_x = _require_number(start, "x")
            from_y = _require_number(start, "y")
            to_x = _require_number(end, "x")
            to_y = _require_number(end, "y")
        else:
            from_x = _require_number(action, "from_x") if "from_x" in action else _require_number(action, "x")
            from_y = _require_number(action, "from_y") if "from_y" in action else _require_number(action, "y")
            to_x = _require_number(action, "to_x")
            to_y = _require_number(action, "to_y")
        duration_ms = _optional_int(action, "duration_ms", 300)
        if duration_ms < 0:
            raise ActionMappingError("field 'duration_ms' must be >= 0")
        button = str(action.get("button", "left")).lower()
        if button not in ("left", "right", "middle"):
            raise ActionMappingError(f"unsupported mouse button {button!r}")
        return (
            {
                "type": "drag",
                "from_x": from_x,
                "from_y": from_y,
                "to_x": to_x,
                "to_y": to_y,
                "duration_ms": duration_ms,
                "button": button,
            },
            kind,
        )
    if kind in ("type", "type_text"):
        text = action.get("text")
        if not isinstance(text, str):
            raise ActionMappingError("missing required string field 'text'")
        return {"type": "type", "text": text}, "type"
    if kind == "key":
        out: dict[str, Any] = {"type": "key"}
        if "keycode" in action and action.get("keycode") is not None:
            out["keycode"] = _optional_int(action, "keycode", 0)
        elif isinstance(action.get("key"), str) and action["key"]:
            out["key"] = action["key"]
        else:
            raise ActionMappingError("key requires 'keycode' or 'key'")
        modifiers = _normalize_modifiers(action.get("modifiers"))
        if modifiers:
            out["modifiers"] = modifiers
        return out, "key"
    if kind == "hotkey":
        accelerator = action.get("accelerator") or action.get("keys")
        if isinstance(accelerator, str) and accelerator:
            return {"type": "hotkey", "accelerator": accelerator}, "hotkey"
        out = {"type": "hotkey"}
        if "keycode" in action and action.get("keycode") is not None:
            out["keycode"] = _optional_int(action, "keycode", 0)
        elif isinstance(action.get("key"), str) and action["key"]:
            out["key"] = action["key"]
        else:
            raise ActionMappingError("hotkey requires 'accelerator' or 'key'/'keycode'")
        modifiers = _normalize_modifiers(action.get("modifiers"))
        if modifiers:
            out["modifiers"] = modifiers
        return out, "hotkey"
    if kind == "scroll":
        out = {
            "type": "scroll",
            "dx": _optional_number(action, "dx", 0.0),
            "dy": _optional_number(action, "dy", 0.0),
        }
        if "x" in action and action.get("x") is not None:
            out["x"] = _require_number(action, "x")
        if "y" in action and action.get("y") is not None:
            out["y"] = _require_number(action, "y")
        return out, "scroll"
    if kind == "move":
        if not isinstance(action.get("x"), (int, float)) or not isinstance(action.get("y"), (int, float)):
            raise ActionMappingError("move requires numeric 'x' and 'y'")
        return {"type": "move", "x": float(action["x"]), "y": float(action["y"])}, "move"
    if kind == "move_path":
        points = action.get("points")
        if not isinstance(points, list) or not points:
            raise ActionMappingError("move_path requires non-empty 'points'")
        norm = []
        for pt in points:
            if isinstance(pt, dict) and isinstance(pt.get("x"), (int, float)) and isinstance(pt.get("y"), (int, float)):
                norm.append({"x": float(pt["x"]), "y": float(pt["y"])})
            elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                norm.append({"x": float(pt[0]), "y": float(pt[1])})
            else:
                raise ActionMappingError("move_path points must be {x,y}")
        return {
            "type": "move_path",
            "points": norm,
            "duration_ms": int(action.get("duration_ms", 300)),
        }, "move_path"
    if kind in ("open_app", "openapp"):
        bundle = (
            action.get("bundle_id")
            or action.get("bundleId")
            or action.get("bundle")
            or action.get("name")
            or action.get("app")
            or action.get("app_name")
        )
        if not isinstance(bundle, str) or not bundle:
            raise ActionMappingError("open_app requires 'bundle_id' or 'name'")
        return {"type": "open_app", "bundle_id": bundle}, "open_app"
    if kind in ("ax_press", "axpress"):
        element_id = action.get("element_id")
        if not isinstance(element_id, str) or not element_id:
            raise ActionMappingError("ax_press requires 'element_id'")
        return {"type": "ax_press", "element_id": element_id}, "ax_press"
    if kind in ("ax_set_value", "axsetvalue"):
        element_id = action.get("element_id")
        if not isinstance(element_id, str) or not element_id:
            raise ActionMappingError("ax_set_value requires 'element_id'")
        text = action.get("text") if "text" in action else action.get("value")
        if not isinstance(text, str):
            raise ActionMappingError("ax_set_value requires string 'text'")
        return {"type": "ax_set_value", "element_id": element_id, "text": text}, "ax_set_value"
    if kind == "wait":
        if "ms" in action:
            ms = _optional_int(action, "ms", 100)
        else:
            ms = _optional_int(action, "duration_ms", 100)
        if ms < 0:
            raise ActionMappingError("wait ms must be >= 0")
        return {"type": "wait", "ms": ms}, "wait"
    raise ActionMappingError(f"unsupported action type {raw_type!r}")


def _error_result(
    action: dict[str, Any] | None,
    code: str,
    message: str,
    **extra: Any,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    error.update(extra)
    return {
        "ok": False,
        "backend": "macos",
        "action": action,
        "error": error,
        "error_code": code,
        "message": message,
    }


class MacOSActionBackend:
    """``ActionBackend`` implementation that executes actions on macOS."""

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        timeout_s: float = 10.0,
        max_restarts: int = 2,
        permission_cache_s: float = 1.0,
        client: MacOSDaemonClient | None = None,
    ) -> None:
        self.client = client or MacOSDaemonClient(
            binary, timeout_s=timeout_s, max_restarts=max_restarts
        )
        self.permission_cache_s = permission_cache_s
        self._lock = threading.RLock()
        self._permissions: dict[str, Any] | None = None
        self._permissions_at = 0.0
        self._latest_epoch: int | None = None
        self._min_epoch = 0

    @property
    def restarts(self) -> int:
        return self.client.restarts

    def permissions(self, *, request: bool = False, refresh: bool = False) -> dict[str, Any]:
        """Return the daemon permission snapshot (cached briefly)."""
        with self._lock:
            now = time.monotonic()
            if (
                not request
                and not refresh
                and self._permissions is not None
                and now - self._permissions_at < self.permission_cache_s
            ):
                return self._permissions
            snapshot = self.client.request("permissions", {"request": bool(request)})
            self._permissions = snapshot
            self._permissions_at = now
            return snapshot

    def _invalidate_permissions(self) -> None:
        self._permissions = None
        self._permissions_at = 0.0

    def cancel(self, epoch: int | None = None) -> dict[str, Any]:
        """Ask the daemon to cancel actions with ``epoch <= epoch`` (or bump)."""
        params: dict[str, Any] = {}
        if epoch is not None:
            params["epoch"] = int(epoch)
        try:
            result = self.client.request("cancel", params)
        except MacOSExecError as exc:
            return _error_result(None, exc.code, exc.message, **exc.details)
        with self._lock:
            if epoch is not None:
                self._min_epoch = max(self._min_epoch, int(epoch) + 1)
            elif isinstance(result.get("epoch"), (int, float)):
                self._min_epoch = max(self._min_epoch, int(result["epoch"]))
        return {"ok": True, "backend": "macos", "result": result}

    def execute(self, action: dict[str, Any], *, epoch: int | None = None) -> dict[str, Any]:
        try:
            native_action, kind = to_native_action(action)
        except ActionMappingError as exc:
            return _error_result(action if isinstance(action, dict) else None, "invalid_request", str(exc))

        if epoch is not None:
            with self._lock:
                if epoch < self._min_epoch or (
                    self._latest_epoch is not None and epoch < self._latest_epoch
                ):
                    return _error_result(
                        action,
                        "cancelled",
                        f"action cancelled: epoch {epoch} is stale "
                        f"(min {self._min_epoch}, latest {self._latest_epoch})",
                        epoch=epoch,
                    )
                if self._latest_epoch is None or epoch > self._latest_epoch:
                    self._latest_epoch = epoch

        required = ACTION_PERMISSIONS.get(kind, ())
        if required:
            try:
                snapshot = self.permissions()
            except MacOSExecError as exc:
                return _error_result(action, exc.code, exc.message, **exc.details)
            missing = [key for key in required if snapshot.get(key) != "granted"]
            if missing:
                hints = [
                    {
                        "permission": key,
                        "name": PERMISSION_HINTS.get(key, {}).get("name", key),
                        "command": f'open "{PERMISSION_HINTS.get(key, {}).get("url", "")}"',
                        "hint": PERMISSION_HINTS.get(key, {}).get("hint", ""),
                    }
                    for key in missing
                ]
                return _error_result(
                    action,
                    "permission_denied",
                    "missing macOS permission(s): " + ", ".join(missing),
                    missing=missing,
                    permissions=snapshot,
                    hints=hints,
                )

        params: dict[str, Any] = {"action": native_action}
        if epoch is not None:
            params["epoch"] = int(epoch)
        try:
            result = self.client.request("exec", params)
        except MacOSRPCError as exc:
            if exc.code == "permission_denied":
                self._invalidate_permissions()
            return _error_result(action, exc.code, exc.message, **exc.details)
        except MacOSExecError as exc:
            return _error_result(action, exc.code, exc.message, **exc.details)
        return {
            "ok": True,
            "backend": "macos",
            "action": action,
            "native_action": native_action,
            "result": result,
        }

    def close(self) -> None:
        self.client.close()
