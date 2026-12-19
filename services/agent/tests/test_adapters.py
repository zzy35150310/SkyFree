import base64
import io
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from PIL import Image

from runtime.diff import diff_frames
from services.agent.adapters import (
    ActionBackend,
    MockActionBackend,
    MockScreen,
    NativeActionBackend,
    NativeBackendError,
    NativeClient,
    NativeScreenBackend,
    ScreenBackend,
)

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


FAKE_DAEMON = f"""#!{sys.executable}
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    if t == "ping":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"pong": True}}}}), flush=True)
    elif t == "capture":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"base64": "{TINY_PNG_B64}", "mime": "image/png"}}}}), flush=True)
    elif t == "exec":
        action = (req.get("params") or {{}}).get("action") or {{}}
        if action.get("type") == "click" and action.get("x") == 999:
            print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "action_failed", "message": "boom"}}}}), flush=True)
        else:
            print(json.dumps({{"id": rid, "ok": True, "result": {{"action": action.get("type"), "method": "fake", "elapsed_ms": 0.1}}}}), flush=True)
    elif t == "shutdown":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"ok": True}}}}), flush=True)
        break
    else:
        print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "unknown", "message": t}}}}), flush=True)
"""

SLEEPY_DAEMON = f"""#!{sys.executable}
import sys, time
for line in sys.stdin:
    time.sleep(5)
"""


def test_mock_screen_scripted_changes_and_diff():
    screen = MockScreen(width=160, height=100)
    f0 = screen.capture()
    f1 = screen.capture()
    diff = diff_frames(f0, f1)
    assert diff.changed
    assert diff.regions
    # Exhausted script -> identical frames
    f2 = screen.capture()
    f3 = screen.capture()
    assert not diff_frames(f2, f3).changed


def test_mock_action_backend_records_and_protocols():
    screen = MockScreen(width=100, height=80, changes=[])
    backend = MockActionBackend(screen)
    assert isinstance(screen, ScreenBackend)
    assert isinstance(backend, ActionBackend)
    res = backend.execute({"type": "click", "x": 10, "y": 10}, epoch=1)
    assert res["ok"] and res["index"] == 1
    assert backend.executed[0]["epoch"] == 1
    fail = MockActionBackend(fail_on={"click"}).execute({"type": "click"})
    assert not fail["ok"] and "scripted failure" in fail["error"]


def test_native_missing_binary_is_clear(tmp_path, monkeypatch):
    monkeypatch.setenv("THUNDER_DISABLE_REPO_BIN", "1")
    monkeypatch.delenv("THUNDER_AGENTD_BIN", raising=False)
    monkeypatch.delenv("THUNDER_AGENTD", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(NativeBackendError) as ei:
        NativeClient(binary=tmp_path / "does-not-exist")
    assert "not found" in str(ei.value)
    with pytest.raises(NativeBackendError) as ei2:
        NativeClient(binary=None)
    assert "thunder-agentd" in str(ei2.value) or "not found" in str(ei2.value)


def test_native_client_protocol_capture_exec_and_errors(tmp_path):
    script = _write_script(tmp_path / "fake-daemon", FAKE_DAEMON)
    client = NativeClient(binary=script, timeout_s=2.0)
    try:
        assert client.ping()["pong"] is True
        screen = NativeScreenBackend(client)
        img = screen.capture()
        assert img.size == (1, 1)
        actions = NativeActionBackend(client)
        res = actions.execute({"type": "click", "x": 5, "y": 6}, epoch=2)
        assert res["ok"] and res["result"]["action"] == "click"
        skipped = actions.execute({"type": "move", "x": 1, "y": 2})
        assert skipped["ok"] and skipped["skipped"]
        with pytest.raises(NativeBackendError) as ei:
            actions.execute({"type": "click", "x": 999, "y": 0})
        assert "action_failed" in str(ei.value)
        with pytest.raises(NativeBackendError):
            actions.execute({"type": "bogus"})
    finally:
        client.close()


def test_native_timeout_restart(tmp_path):
    script = _write_script(tmp_path / "sleepy-daemon", SLEEPY_DAEMON)
    client = NativeClient(binary=script, timeout_s=0.1, max_restarts=1)
    try:
        with pytest.raises(NativeBackendError) as ei:
            client.ping()
        assert "timed out" in str(ei.value)
        assert client.restarts == 1
    finally:
        client.close()
