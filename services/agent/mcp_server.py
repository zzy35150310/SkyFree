"""Minimal stdio MCP server exposing thunder-agentd desktop control as MCP tools.

Speaks newline-delimited JSON-RPC 2.0 (MCP stdio transport). No third-party
dependency: talks directly to the native ``thunder-agentd`` daemon.
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SERVER_NAME = "skyfree"
SERVER_VERSION = "0.1.0"
PROTOCOL_VERSION = "2024-11-05"

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_daemon_binary(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise FileNotFoundError(f"thunder-agentd not found: {explicit}")
    candidates: list[str | Path] = []
    for env_name in ("THUNDER_AGENTD_BIN", "THUNDER_AGENTD"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(value)
    candidates.extend(
        [
            REPO_ROOT / "native" / ".build" / "release" / "thunder-agentd",
            REPO_ROOT / "native" / ".build" / "debug" / "thunder-agentd",
        ]
    )
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "thunder-agentd not found. Build it with `cd native && swift build` "
        "or set THUNDER_AGENTD_BIN."
    )


class DaemonClient:
    """Thread-safe JSONL client for a long-lived thunder-agentd process."""

    def __init__(self, binary: str | Path | None = None, *, timeout_s: float = 30.0) -> None:
        self.binary = find_daemon_binary(str(binary) if binary else None)
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 0

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [str(self.binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def request(self, msg_type: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            self._next_id += 1
            rid = self._next_id
            payload: dict[str, Any] = {"id": rid, "type": msg_type}
            if params:
                payload["params"] = params
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            deadline = time.monotonic() + self.timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._kill()
                    raise TimeoutError(f"daemon timed out on {msg_type}")
                line = self._read_line(remaining)
                if line is None:
                    self._kill()
                    raise RuntimeError(f"daemon closed connection on {msg_type}")
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if message.get("id") == rid:
                    if not message.get("ok"):
                        error = message.get("error") or {}
                        raise RuntimeError(
                            f"{error.get('code', 'error')}: {error.get('message', '')}"
                        )
                    return message.get("result") or {}

    def _read_line(self, timeout_s: float) -> str | None:
        assert self._proc is not None and self._proc.stdout
        stdout = self._proc.stdout
        result: list[str] = []
        finished = threading.Event()

        def _reader() -> None:
            try:
                line = stdout.readline()
            except Exception:
                line = ""
            result.append(line)
            finished.set()

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()
        if not finished.wait(timeout_s):
            return None
        line = result[0] if result else ""
        return line if line else None

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._kill()


TOOLS: list[dict[str, Any]] = [
    {
        "name": "permissions",
        "description": "Query macOS TCC permission status (accessibility, screen recording, input monitoring, microphone).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "screenshot",
        "description": "Capture the screen as a PNG image (returns image content plus metadata).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "display": {"type": "integer", "description": "Display index (default 0)."},
                "include_cursor": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "ax_snapshot",
        "description": "Read the macOS Accessibility tree of the frontmost app (or a pid) as compressed JSON elements.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pid": {"type": "integer", "description": "Optional process id; defaults to frontmost app."},
                "max_nodes": {"type": "integer", "default": 300},
                "max_depth": {"type": "integer", "default": 8},
            },
        },
    },
    {
        "name": "click",
        "description": "Click at global screen coordinates (top-left origin).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "clicks": {"type": "integer", "default": 1},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "type_text",
        "description": "Type text (supports Chinese/Unicode) into the focused element.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "key",
        "description": "Press a single key with optional modifiers (e.g. key='return', modifiers=['cmd']).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "keycode": {"type": "integer"},
                "modifiers": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "hotkey",
        "description": "Send a hotkey accelerator such as 'cmd+shift+s' or 'cmd+c'.",
        "inputSchema": {
            "type": "object",
            "properties": {"accelerator": {"type": "string"}},
            "required": ["accelerator"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll the wheel by dx/dy pixels (optionally moving to x,y first).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dx": {"type": "number", "default": 0},
                "dy": {"type": "number", "default": 0},
                "x": {"type": "number"},
                "y": {"type": "number"},
            },
        },
    },
    {
        "name": "drag",
        "description": "Drag from (from_x, from_y) to (to_x, to_y).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "from_x": {"type": "number"},
                "from_y": {"type": "number"},
                "to_x": {"type": "number"},
                "to_y": {"type": "number"},
                "duration_ms": {"type": "integer", "default": 300},
            },
            "required": ["from_x", "from_y", "to_x", "to_y"],
        },
    },
    {
        "name": "open_app",
        "description": "Open and activate an application by bundle id (e.g. com.apple.TextEdit).",
        "inputSchema": {
            "type": "object",
            "properties": {"bundle_id": {"type": "string"}},
            "required": ["bundle_id"],
        },
    },
    {
        "name": "ax_press",
        "description": "Press an accessibility element by its element id from ax_snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {"element_id": {"type": "string"}},
            "required": ["element_id"],
        },
    },
    {
        "name": "ax_set_value",
        "description": "Set the value of an accessibility element by its element id.",
        "inputSchema": {
            "type": "object",
            "properties": {"element_id": {"type": "string"}, "text": {"type": "string"}},
            "required": ["element_id", "text"],
        },
    },
    {
        "name": "wait",
        "description": "Sleep for a number of milliseconds.",
        "inputSchema": {
            "type": "object",
            "properties": {"ms": {"type": "integer", "default": 200}},
        },
    },
    {
        "name": "fim_predict",
        "description": "Capture the current screen and run the local FIM Predictor 1.0 v1 model (structured GRU, future 1s UI change prediction: change_type/component/intent/time_to_change/confidence/uncertainty_flag). Captures `frames` screenshots (max 16) spaced by interval_ms to build the 8-frame history; pass frames=8 for a full history. Supports ONNX Runtime (auto -> PyTorch fallback). Shadow/reference ONLY: never produces or executes actions, and all real actions still require PolicyEngine/Guardian review. The v1 checkpoint was trained on synthetic data only; real-world accuracy is unverified.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "frames": {"type": "integer", "default": 1, "description": "Total screenshots to capture (8 gives a full history window)."},
                "interval_ms": {"type": "integer", "default": 0, "description": "Delay between captures in milliseconds."},
                "dt": {"type": "number", "default": 1.0, "description": "Prediction horizon in seconds."},
                "checkpoint": {"type": "string", "description": "Optional v1 predictor checkpoint path."},
                "onnx": {"type": "string", "description": "Optional v1 ONNX model path."},
                "backend": {"type": "string", "enum": ["auto", "onnx", "torch", "off"], "default": "auto", "description": "Inference backend; auto prefers ONNX Runtime and falls back to PyTorch."},
            },
        },
    },
    {
        "name": "video_info",
        "description": "Probe a local video file (duration, width, height, fps, audio) with ffprobe.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "video_edit",
        "description": "Edit a local video with ffmpeg using natural language (trim, concat, compress, gif, subtitles, speed, crop, rotate, mute, add_music...).",
        "inputSchema": {
            "type": "object",
            "properties": {"task": {"type": "string", "description": "e.g. 把 /path/a.mp4 剪成前 5 秒并压缩"}},
            "required": ["task"],
        },
    },
]


def _text_content(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


class MCPServer:
    def __init__(self, client: DaemonClient | None = None) -> None:
        self.client = client or DaemonClient()
        self.predictor: Any = None

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        msg_id = message.get("id")
        if msg_id is None:
            return None  # notification
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                params = message.get("params") or {}
                result = self.call_tool(params.get("name", ""), params.get("arguments") or {})
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [_text_content(f"error: {exc}")],
                    "isError": True,
                },
            }

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "permissions":
            data = self.client.request("permissions")
            return {"content": [_text_content(json.dumps(data, ensure_ascii=False))]}
        if name == "screenshot":
            params: dict[str, Any] = {
                "format": "png",
                "include_cursor": bool(args.get("include_cursor", False)),
            }
            if args.get("display") is not None:
                params["display"] = int(args["display"])
            data = self.client.request("capture", params)
            b64 = data.get("base64")
            if not b64 and data.get("path"):
                b64 = base64.b64encode(Path(data["path"]).read_bytes()).decode("ascii")
            meta = {k: v for k, v in data.items() if k != "base64"}
            content: list[dict[str, Any]] = [_text_content(json.dumps(meta, ensure_ascii=False))]
            if b64:
                content.append({"type": "image", "data": b64, "mimeType": "image/png"})
            return {"content": content}
        if name == "ax_snapshot":
            params = {}
            if args.get("pid") is not None:
                params["pid"] = int(args["pid"])
            if args.get("max_nodes") is not None:
                params["max_nodes"] = int(args["max_nodes"])
            if args.get("max_depth") is not None:
                params["max_depth"] = int(args["max_depth"])
            data = self.client.request("ax_snapshot", params)
            return {"content": [_text_content(json.dumps(data, ensure_ascii=False))]}
        if name == "wait":
            ms = int(args.get("ms", 200))
            time.sleep(max(0, ms) / 1000.0)
            return {"content": [_text_content(f"waited {ms}ms")]}
        if name == "fim_predict":
            from PIL import Image
            from runtime.fim_predictor_v1 import V1PredictorRuntime
            from runtime.fim_runtime_api import shadow_safety_block

            backend = str(args.get("backend") or "auto").lower().strip()
            if backend == "off":
                payload = {
                    "frames_captured": 0, "interval_ms": 0, "screen": {},
                    "result": None, "disabled": True, "safety": shadow_safety_block(),
                }
                return {"content": [_text_content(json.dumps(payload, ensure_ascii=False))]}
            if self.predictor is None:
                self.predictor = V1PredictorRuntime(
                    checkpoint=args.get("checkpoint") or None,
                    onnx_path=args.get("onnx") or None,
                    backend=backend,
                )
            frames = max(1, min(16, int(args.get("frames", 1) or 1)))
            interval_ms = max(0, min(2000, int(args.get("interval_ms", 0) or 0)))
            dt = float(args.get("dt", 1.0))
            result: dict[str, Any] | None = None
            meta: dict[str, Any] = {}
            for i in range(frames):
                if i and interval_ms:
                    time.sleep(interval_ms / 1000.0)
                data = self.client.request("capture", {"format": "png", "include_cursor": False})
                meta = {k: v for k, v in data.items() if k != "base64"}
                b64 = data.get("base64")
                if not b64 and data.get("path"):
                    b64 = base64.b64encode(Path(data["path"]).read_bytes()).decode("ascii")
                if not b64:
                    return {"content": [_text_content("error: capture returned no image")], "isError": True}
                image = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                result = self.predictor.observe(image, dt=dt)
            payload = {
                "frames_captured": frames,
                "interval_ms": interval_ms,
                "screen": meta,
                "result": result,
                "shadow_mode": True,
                "may_execute": False,
                "requires_policy_review": True,
                "safety": shadow_safety_block(),
            }
            return {
                "content": [_text_content(json.dumps(payload, ensure_ascii=False))],
                "isError": bool(result and result.get("error")),
            }
        if name == "video_info":
            from services.agent.skills.video_edit import ffprobe_metadata
            meta = ffprobe_metadata(str(args["path"]))
            return {"content": [_text_content(json.dumps(meta, ensure_ascii=False))]}
        if name == "video_edit":
            from services.agent.skills.video_pipeline import execute_video_task_smart
            result = execute_video_task_smart(str(args["task"]))
            if result is None:
                return {"content": [_text_content("error: not a video editing task")], "isError": True}
            return {"content": [_text_content(json.dumps(result, ensure_ascii=False))]}

        action = self._to_action(name, args)
        data = self.client.request("exec", {"action": action})
        return {"content": [_text_content(json.dumps(data, ensure_ascii=False))]}

    @staticmethod
    def _to_action(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "click":
            button = args.get("button", "left")
            clicks = int(args.get("clicks", 1))
            if button == "right":
                action_type = "right_click"
            elif clicks >= 2 and button == "left":
                action_type = "double_click"
            else:
                action_type = "click"
            return {"type": action_type, "x": args["x"], "y": args["y"], "clicks": clicks}
        if name == "type_text":
            return {"type": "type", "text": args["text"]}
        if name == "key":
            action: dict[str, Any] = {"type": "key"}
            if args.get("keycode") is not None:
                action["keycode"] = args["keycode"]
            if args.get("key") is not None:
                action["key"] = args["key"]
            if args.get("modifiers"):
                action["modifiers"] = args["modifiers"]
            return action
        if name == "hotkey":
            return {"type": "hotkey", "accelerator": args["accelerator"]}
        if name == "scroll":
            return {
                "type": "scroll",
                "dx": args.get("dx", 0),
                "dy": args.get("dy", 0),
                "x": args.get("x"),
                "y": args.get("y"),
            }
        if name == "drag":
            return {
                "type": "drag",
                "from_x": args["from_x"],
                "from_y": args["from_y"],
                "to_x": args["to_x"],
                "to_y": args["to_y"],
                "duration_ms": int(args.get("duration_ms", 300)),
            }
        if name == "open_app":
            return {"type": "open_app", "bundle_id": args["bundle_id"]}
        if name == "ax_press":
            return {"type": "ax_press", "element_id": args["element_id"]}
        if name == "ax_set_value":
            return {"type": "ax_set_value", "element_id": args["element_id"], "text": args["text"]}
        raise ValueError(f"unknown tool: {name}")

    def close(self) -> None:
        if self.predictor is not None:
            try:
                self.predictor.close()
            except Exception:
                pass
            self.predictor = None
        if self.client is not None:
            self.client.close()


def serve(server: MCPServer | None = None) -> int:
    srv = server or MCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = srv.handle(message)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
