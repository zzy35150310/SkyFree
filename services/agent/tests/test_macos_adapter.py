import base64
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from PIL import Image

from services.agent.adapters import BackendError, ScreenBackend
from services.agent.adapters.macos import (
    MSSScreenBackend,
    MacOSBackendError,
    MacOSScreenBackend,
    available,
    create_screen_backend,
    find_agentd_binary,
    query_permissions,
)

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)

FAKE_DAEMON = f"""#!{sys.executable}
import base64, json, os, sys
TINY = "{TINY_PNG_B64}"
log_path = os.environ.get("FAKE_PARAMS_LOG")
deny = os.environ.get("FAKE_DENY") == "1"
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    params = req.get("params") or {{}}
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"type": t, "params": params}}) + "\\n")
    if t == "ping":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"pong": True}}}}), flush=True)
    elif t == "permissions":
        print(json.dumps({{"id": rid, "ok": True, "result": {{
            "screen_recording": "denied" if deny else "granted",
            "accessibility": "denied",
        }}}}), flush=True)
    elif t == "capture":
        if deny:
            print(json.dumps({{"id": rid, "ok": False, "error": {{
                "code": "permission_denied", "message": "screen recording not granted"
            }}}}), flush=True)
            continue
        data = base64.b64decode(TINY)
        path = params.get("path")
        display = params.get("display", 0)
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data)
            result = {{"path": path, "width": 1, "height": 1, "display": display, "mime": "image/png"}}
        else:
            result = {{"base64": TINY, "width": 1, "height": 1, "display": display, "mime": "image/png"}}
        print(json.dumps({{"id": rid, "ok": True, "result": result}}), flush=True)
    elif t == "shutdown":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"ok": True}}}}), flush=True)
        break
    else:
        print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "unknown", "message": t}}}}), flush=True)
"""


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_find_binary_and_available(tmp_path, monkeypatch):
    monkeypatch.delenv("THUNDER_AGENTD_BIN", raising=False)
    monkeypatch.delenv("THUNDER_AGENTD", raising=False)
    fake = _write_script(tmp_path / "fake-agentd", FAKE_DAEMON)
    monkeypatch.setenv("THUNDER_AGENTD_BIN", str(fake))
    assert find_agentd_binary() == fake.resolve()
    assert available()
    assert MacOSScreenBackend.available()

    missing = tmp_path / "nope"
    assert find_agentd_binary(missing) is None
    assert not available(missing)
    with pytest.raises(MacOSBackendError) as ei:
        MacOSScreenBackend(binary=missing)
    assert "thunder-agentd" in str(ei.value)


def test_capture_base64_and_protocol(tmp_path):
    fake = _write_script(tmp_path / "fake-agentd", FAKE_DAEMON)
    log = tmp_path / "params.jsonl"
    os.environ["FAKE_PARAMS_LOG"] = str(log)
    backend = MacOSScreenBackend(binary=fake, display=1, timeout_s=2.0)
    try:
        assert isinstance(backend, ScreenBackend)
        img = backend.capture()
        assert isinstance(img, Image.Image)
        assert img.size == (1, 1) and img.mode == "RGB"
        assert backend.last_result["display"] == 1
        assert backend.last_result["width"] == 1

        b64 = backend.capture_base64(display=2)
        assert base64.b64decode(b64).startswith(b"\x89PNG")
        assert backend.last_result["display"] == 2

        entries = [json.loads(line) for line in log.read_text().splitlines()]
        captures = [e for e in entries if e["type"] == "capture"]
        assert captures[0]["params"]["display"] == 1
        assert captures[0]["params"]["format"] == "png"
        assert captures[1]["params"]["display"] == 2
        assert "path" not in captures[1]["params"]
    finally:
        backend.close()
        os.environ.pop("FAKE_PARAMS_LOG", None)


def test_capture_save_path_and_include_base64(tmp_path):
    fake = _write_script(tmp_path / "fake-agentd", FAKE_DAEMON)
    out = tmp_path / "shots" / "frame.png"
    backend = MacOSScreenBackend(binary=fake, timeout_s=2.0)
    try:
        img = backend.capture(save_path=out, include_base64=True)
        assert out.exists()
        assert out.read_bytes().startswith(b"\x89PNG")
        assert img.size == (1, 1)
        assert backend.last_result["path"] == str(out)
        assert base64.b64decode(backend.last_result["base64"]).startswith(b"\x89PNG")

        # Constructor-level default save_path is used when not overridden.
        default_out = tmp_path / "default.png"
        backend.save_path = default_out
        backend.capture()
        assert default_out.exists()
    finally:
        backend.close()


def test_capture_permission_denied_is_clear(tmp_path, monkeypatch):
    fake = _write_script(tmp_path / "fake-agentd", FAKE_DAEMON)
    monkeypatch.setenv("FAKE_DENY", "1")
    backend = MacOSScreenBackend(binary=fake, timeout_s=2.0)
    try:
        with pytest.raises(MacOSBackendError) as ei:
            backend.capture()
        msg = str(ei.value)
        assert "permission" in msg.lower()
        assert "Screen Recording" in msg
        perms = backend.permissions()
        assert perms["screen_recording"] == "denied"
        assert query_permissions(fake)["accessibility"] == "denied"
    finally:
        backend.close()


def test_mss_fallback_optional():
    try:
        import mss  # noqa: F401
    except Exception:
        with pytest.raises(MacOSBackendError) as ei:
            MSSScreenBackend()
        assert "mss" in str(ei.value)
    else:  # pragma: no cover
        assert isinstance(MSSScreenBackend(), ScreenBackend)


def test_create_screen_backend_errors_when_nothing_available(tmp_path):
    missing = tmp_path / "no-daemon"
    try:
        import mss  # noqa: F401
    except Exception:
        with pytest.raises(BackendError) as ei:
            create_screen_backend(missing)
        assert "thunder-agentd" in str(ei.value)
    else:  # pragma: no cover
        backend = create_screen_backend(missing)
        assert isinstance(backend, ScreenBackend)
        backend.close()
