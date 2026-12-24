"""SkyFree 安卓助手（PWA 移动端）本地服务。

只依赖 Python 标准库；手机与 Mac 在同一 Wi-Fi 时，用
``python scripts/android_assistant.py --host 0.0.0.0`` 启动，手机浏览器打开
Mac 的局域网 IP 即可使用；在 Chrome 菜单里“添加到主屏幕”后就是类 App 体验。
后续可把同一套 PWA 用 Capacitor / WebView 包成 APK（见 apps/android/README.md）。
"""
from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import socket
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEB_DIR = Path(__file__).resolve().parent / "web"
PREDICTOR_CKPT = ROOT / "models" / "fim-predictor-1.1" / "fim-predictor-1.1-250k.pt"
PREDICTOR_ONNX = ROOT / "models" / "fim-predictor-1.1" / "fim-predictor-1.1-250k.onnx"
PREDICTOR_MANIFEST = ROOT / "models" / "fim-predictor-1.1" / "manifest.json"
MAX_BODY_BYTES = 64 * 1024
MAX_MESSAGE_CHARS = 4000

ChatFn = Callable[[str, str], dict[str, Any]]


def _canned_reply(message: str) -> str:
    try:
        from services.agent.chat import _canned
        return _canned(message)
    except Exception:
        return "你好，我是 SkyFree 安卓助手。可以问我问题，或让我帮你写作、解释概念。"


class MobileAssistantApp:
    """移动端助手的纯业务逻辑（便于单测注入 chat_fn）。"""

    def __init__(
        self,
        *,
        web_dir: str | Path = WEB_DIR,
        chat_fn: ChatFn | None = None,
        offline: bool = False,
    ) -> None:
        self.web_dir = Path(web_dir).resolve()
        self.chat_fn = chat_fn
        self.offline = bool(offline)

    def health(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        tier = "250k"
        variant = "motion_250k"
        if PREDICTOR_MANIFEST.is_file():
            try:
                manifest = json.loads(PREDICTOR_MANIFEST.read_text(encoding="utf-8"))
                preferred = str(manifest.get("preferred_tier") or tier)
                tier = preferred
                variant = str(manifest.get("preferred_variant") or variant)
                for item in manifest.get("tiers") or []:
                    if item.get("tier") == preferred:
                        best = item.get("synthetic_val") or {}
                        metrics = {
                            "joint_acc": best.get("joint_acc"),
                            "val_loss": best.get("val_loss"),
                            "time_mae": best.get("time_mae"),
                            "source_note": manifest.get("training_data", {}).get("note"),
                        }
                        break
            except Exception:
                metrics = {}
        return {
            "ok": True,
            "service": "skyfree-mobile",
            "version": "0.1.0",
            "mode": "offline" if self.offline else "chat",
            "fim": {
                "model": f"fim-predictor-1.1-{tier}",
                "tier": tier,
                "variant": variant,
                "checkpoint_ready": PREDICTOR_CKPT.is_file(),
                "onnx_ready": PREDICTOR_ONNX.is_file(),
                "shadow_mode": True,
                "predictor_may_execute": False,
                "metrics": metrics,
            },
        }

    def chat(self, message: str, session: str = "mobile") -> dict[str, Any]:
        msg = (message or "").strip()
        if not msg:
            raise ValueError("消息不能为空")
        if len(msg) > MAX_MESSAGE_CHARS:
            raise ValueError(f"消息过长（最多 {MAX_MESSAGE_CHARS} 字）")
        sess = (session or "mobile").strip()[:64] or "mobile"
        if self.offline:
            reply = _canned_reply(msg)
            return {"ok": True, "reply": reply, "model": "canned", "errors": []}
        if self.chat_fn is not None:
            result = self.chat_fn(msg, sess)
            if not isinstance(result, dict):
                return {"ok": True, "reply": str(result), "model": "custom", "errors": []}
            result.setdefault("ok", True)
            return result
        try:
            from services.agent.chat import chat
            return asyncio.run(chat(msg, session=f"mobile-{sess}"))
        except Exception as exc:  # noqa: BLE001 - 手机端永远得到可读回复
            return {
                "ok": True,
                "reply": _canned_reply(msg),
                "model": "canned",
                "errors": [f"{type(exc).__name__}: {exc}"],
            }


class MobileAssistantHandler(BaseHTTPRequestHandler):
    server_version = "SkyFreeMobile/0.1"

    @property
    def app(self) -> MobileAssistantApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if getattr(self.server, "quiet", False):
            return
        sys.stderr.write("[mobile] " + (fmt % args) + "\n")

    # -- helpers ---------------------------------------------------------
    def _send(self, status: int, data: bytes, content_type: str, cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        # 允许 Capacitor APK（http://localhost）跨域访问 Mac 上的本地服务。
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _serve_static(self, rel: str) -> None:
        rel = unquote(rel).lstrip("/") or "index.html"
        candidate = (self.app.web_dir / rel).resolve()
        root = self.app.web_dir.resolve()
        if candidate != root and root not in candidate.parents:
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "forbidden"})
            return
        if not candidate.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            return
        ctype = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        if candidate.suffix == ".webmanifest":
            ctype = "application/manifest+json"
        if candidate.suffix in (".html", ".js", ".css", ".webmanifest"):
            ctype += "; charset=utf-8"
        cache = "no-cache" if candidate.suffix in (".html", ".js", ".webmanifest") else "public, max-age=86400"
        self._send(HTTPStatus.OK, candidate.read_bytes(), ctype, cache=cache)

    # -- HTTP methods ----------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(HTTPStatus.NO_CONTENT, b"", "text/plain; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, self.app.health())
            return
        if path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "unknown api"})
            return
        self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/chat":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "unknown api"})
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid body size"})
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("body must be an object")
            result = self.app.chat(str(body.get("message") or ""), str(body.get("session") or "mobile"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid json"})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return
        self._send_json(HTTPStatus.OK, result)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    app: MobileAssistantApp | None = None,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, int(port)), MobileAssistantHandler)
    server.app = app or MobileAssistantApp()  # type: ignore[attr-defined]
    server.quiet = quiet  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server


def _lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python scripts/android_assistant.py",
                                     description="SkyFree 安卓助手（PWA 移动端）本地服务")
    parser.add_argument("--host", default="127.0.0.1",
                        help="监听地址；手机局域网访问请用 0.0.0.0（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--offline", action="store_true", help="只用本地预设回复，不调用 DeepSeek/Ollama")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    app = MobileAssistantApp(offline=args.offline)
    server = create_server(args.host, args.port, app=app, quiet=args.quiet)
    print(f"SkyFree 安卓助手已启动：http://127.0.0.1:{args.port}", flush=True)
    if args.host in ("0.0.0.0", "::"):
        ip = _lan_ip()
        if ip:
            print(f"手机同一 Wi-Fi 访问：http://{ip}:{args.port} （Chrome 菜单 → 添加到主屏幕）", flush=True)
        else:
            print("手机访问：请用 Mac 的局域网 IP + 端口", flush=True)
    else:
        print("提示：手机访问请加 --host 0.0.0.0", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())