"""Native ``thunder-agentd`` subprocess adapter (stdin/stdout JSONL RPC)."""
from __future__ import annotations

import base64
import io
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

from PIL import Image

from .base import BackendError

DEFAULT_BINARY = "thunder-agentd"


class NativeBackendError(BackendError):
    """Native daemon is missing, crashed, timed out or returned an RPC error."""


class NativeClient:
    """Line-delimited JSON RPC client with timeout and automatic restart."""

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        args: list[str] | None = None,
        timeout_s: float = 5.0,
        max_restarts: int = 2,
    ) -> None:
        resolved = binary
        if not resolved:
            resolved = os.environ.get("THUNDER_AGENTD_BIN") or os.environ.get("THUNDER_AGENTD")
        if not resolved and not os.environ.get("THUNDER_DISABLE_REPO_BIN"):
            repo_root = Path(__file__).resolve().parents[3]
            for candidate in (
                repo_root / "native" / ".build" / "debug" / DEFAULT_BINARY,
                repo_root / "native" / ".build" / "release" / DEFAULT_BINARY,
            ):
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    resolved = str(candidate)
                    break
        if not resolved:
            resolved = shutil.which(DEFAULT_BINARY)
        if not resolved:
            raise NativeBackendError(
                "thunder-agentd not found. Build native/ (swift build) or pass "
                "--native-bin / set THUNDER_AGENTD; use --backend mock for offline demos."
            )
        path = Path(resolved)
        if not path.exists():
            raise NativeBackendError(f"thunder-agentd binary not found: {path}")
        self.binary = str(path)
        if args is None:
            args = shlex.split(os.environ.get("THUNDER_AGENTD_ARGS", ""))
            if not args and path.name == "SkyFree":
                args = ["--daemon"]
        self.args = list(args)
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
            self._proc = subprocess.Popen(
                [self.binary, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise NativeBackendError(f"failed to start thunder-agentd: {exc}") from exc
        self._lines = queue.Queue()
        proc = self._proc

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    self._lines.put(line)
            except Exception:  # pragma: no cover - stream closed
                pass
            finally:
                self._lines.put(None)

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
            raise NativeBackendError(
                f"thunder-agentd unavailable after {self.restarts} restart(s): {reason}"
            )
        self.restarts += 1
        self._kill()
        self._start()

    def request(
        self,
        type: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        retry: bool = True,
    ) -> dict[str, Any]:
        timeout = self.timeout_s if timeout_s is None else timeout_s
        with self._lock:
            for attempt in range(2 if retry else 1):
                if self._proc is None or self._proc.poll() is not None:
                    if self._proc is not None:
                        self._restart("process exited")
                    else:
                        self._start()
                self._seq += 1
                req_id = f"r{self._seq}"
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
                    raise NativeBackendError(f"failed to write request: {exc}") from exc
                deadline = time.monotonic() + timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if attempt == 0:
                            self._restart(f"request {type!r} timed out after {timeout}s")
                            break
                        raise NativeBackendError(
                            f"request {type!r} timed out after {timeout}s"
                        )
                    try:
                        raw = self._lines.get(timeout=remaining)
                    except queue.Empty:
                        continue
                    if raw is None:
                        if attempt == 0:
                            self._restart("daemon closed stdout")
                            break
                        raise NativeBackendError("thunder-agentd closed stdout")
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
                        raise NativeBackendError(
                            f"{err.get('code', 'rpc_error')}: {err.get('message', 'unknown error')}"
                        )
                    return msg.get("result") or {}
            raise NativeBackendError(f"request {type!r} failed")

    def ping(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self.request("ping", timeout_s=timeout_s)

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


class NativeScreenBackend:
    def __init__(self, client: NativeClient, *, format: str = "png") -> None:
        self.client = client
        self.format = format

    def capture(self) -> Image.Image:
        result = self.client.request("capture", {"format": self.format})
        b64 = result.get("base64")
        if b64:
            data = base64.b64decode(b64)
            return Image.open(io.BytesIO(data)).convert("RGB")
        path = result.get("path")
        if path:
            return Image.open(path).convert("RGB")
        raise NativeBackendError("capture response contained neither base64 nor path")

    def close(self) -> None:
        return None


def _to_native_action(action: dict[str, Any]) -> dict[str, Any] | None:
    kind = str(action.get("type", "")).lower()
    if kind == "click":
        return {
            "type": "click",
            "x": float(action.get("x", 0)),
            "y": float(action.get("y", 0)),
            "button": action.get("button", "left"),
            "clicks": int(action.get("clicks", 1)),
        }
    if kind == "double_click":
        return {"type": "double_click", "x": float(action.get("x", 0)), "y": float(action.get("y", 0))}
    if kind == "right_click":
        return {"type": "right_click", "x": float(action.get("x", 0)), "y": float(action.get("y", 0))}
    if kind == "drag":
        return {
            "type": "drag",
            "from_x": float(action.get("from_x", action.get("x", 0))),
            "from_y": float(action.get("from_y", action.get("y", 0))),
            "to_x": float(action.get("to_x", 0)),
            "to_y": float(action.get("to_y", 0)),
            "duration_ms": int(action.get("duration_ms", 300)),
        }
    if kind in ("type", "type_text"):
        return {"type": "type", "text": str(action.get("text", ""))}
    if kind == "key":
        out: dict[str, Any] = {"type": "key"}
        if "keycode" in action:
            out["keycode"] = int(action["keycode"])
        elif "key" in action:
            out["key"] = str(action["key"])
        if action.get("modifiers"):
            out["modifiers"] = action["modifiers"]
        return out
    if kind == "scroll":
        return {
            "type": "scroll",
            "dx": float(action.get("dx", 0)),
            "dy": float(action.get("dy", 0)),
            "x": float(action.get("x", 0)),
            "y": float(action.get("y", 0)),
        }
    if kind == "wait":
        return {"type": "wait", "ms": int(action.get("ms", 100))}
    if kind == "ax_press":
        return {"type": "ax_press", "element_id": str(action.get("element_id", ""))}
    if kind == "ax_set_value":
        return {
            "type": "ax_set_value",
            "element_id": str(action.get("element_id", "")),
            "text": str(action.get("text", "")),
        }
    if kind == "move":
        return None
    raise NativeBackendError(f"unsupported native action type: {kind!r}")


class NativeActionBackend:
    def __init__(self, client: NativeClient) -> None:
        self.client = client

    def execute(self, action: dict[str, Any], *, epoch: int | None = None) -> dict[str, Any]:
        native_action = _to_native_action(action)
        if native_action is None:
            return {"ok": True, "backend": "native", "skipped": True, "reason": "move handled by motion plan"}
        params: dict[str, Any] = {"action": native_action}
        if epoch is not None:
            params["epoch"] = epoch
        result = self.client.request("exec", params)
        return {"ok": True, "backend": "native", "result": result, "action": action}

    def close(self) -> None:
        return None
