import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from services.agent.adapters.base import ActionBackend
from services.agent.adapters.macos_exec import (
    MacOSActionBackend,
    MacOSDaemonClient,
    to_native_action,
)

GRANTED = {
    "accessibility": "granted",
    "screen_recording": "granted",
    "post_events": "granted",
    "input_monitoring": "granted",
    "microphone": "granted",
}

FAKE_DAEMON_TEMPLATE = """#!{python}
import json, os, sys, time
from pathlib import Path

log_path = os.environ.get("FAKE_DAEMON_LOG")
sleep_once = os.environ.get("FAKE_SLEEP_ONCE")

def record(obj):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\\n")

perms = json.loads(os.environ.get("FAKE_PERMISSIONS", "{{}}"))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    params = req.get("params") or {{}}
    if t == "permissions":
        record(req)
        print(json.dumps({{"id": rid, "ok": True, "result": perms}}), flush=True)
    elif t == "cancel":
        record(req)
        epoch = params.get("epoch", 0)
        print(json.dumps({{"id": rid, "ok": True, "result": {{"cancelled": True, "epoch": int(epoch) + 1}}}}), flush=True)
    elif t == "exec":
        record(req)
        action = params.get("action") or {{}}
        if sleep_once and action.get("type") == "click" and action.get("x") == 42:
            marker = Path(sleep_once)
            if not marker.exists():
                marker.write_text("1", encoding="utf-8")
                time.sleep(5)
        if action.get("type") == "click" and action.get("x") == 999:
            print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "permission_denied", "message": "rpc denied"}}}}), flush=True)
        elif action.get("type") == "click" and action.get("x") == 12345:
            print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "cancelled", "message": "Action cancelled by epoch"}}}}), flush=True)
        else:
            print(json.dumps({{"id": rid, "ok": True, "result": {{"action": action.get("type"), "method": "fake", "elapsed_ms": 0.1}}}}), flush=True)
    elif t == "shutdown":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"ok": True}}}}), flush=True)
        break
    else:
        print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "unknown_type", "message": str(t)}}}}), flush=True)
"""


def _write_daemon(tmp_path: Path) -> Path:
    script = tmp_path / "fake-daemon"
    script.write_text(FAKE_DAEMON_TEMPLATE.format(python=sys.executable), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    # Warm the executable once so macOS first-run validation does not count
    # against the short RPC timeout used by the timeout test.
    subprocess.run(
        [str(script)],
        input=json.dumps({"id": "warm", "type": "shutdown"}) + "\n",
        text=True,
        capture_output=True,
        timeout=10,
    )
    return script


def _make_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    permissions: dict[str, str] | None = None,
    timeout_s: float = 2.0,
    sleep_once: bool = False,
) -> tuple[MacOSActionBackend, Path]:
    script = _write_daemon(tmp_path)
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("FAKE_DAEMON_LOG", str(log))
    monkeypatch.setenv("FAKE_PERMISSIONS", json.dumps(permissions or GRANTED))
    if sleep_once:
        monkeypatch.setenv("FAKE_SLEEP_ONCE", str(tmp_path / "sleep-marker"))
    else:
        monkeypatch.delenv("FAKE_SLEEP_ONCE", raising=False)
    client = MacOSDaemonClient(script, timeout_s=timeout_s, max_restarts=2)
    backend = MacOSActionBackend(client=client, permission_cache_s=0)
    return backend, log


def _requests(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]


def test_action_backend_protocol_and_all_mappings(tmp_path, monkeypatch):
    backend, log = _make_backend(tmp_path, monkeypatch)
    assert isinstance(backend, ActionBackend)
    cases = [
        ({"type": "click", "x": 1, "y": 2, "button": "right", "clicks": 2},
         {"type": "click", "x": 1.0, "y": 2.0, "button": "right", "clicks": 2}),
        ({"type": "double_click", "x": 3, "y": 4}, {"type": "double_click", "x": 3.0, "y": 4.0}),
        ({"type": "right_click", "x": 5, "y": 6}, {"type": "right_click", "x": 5.0, "y": 6.0}),
        ({"type": "drag", "from_x": 1, "from_y": 2, "to_x": 3, "to_y": 4, "duration_ms": 150},
         {"type": "drag", "from_x": 1.0, "from_y": 2.0, "to_x": 3.0, "to_y": 4.0,
          "duration_ms": 150, "button": "left"}),
        ({"type": "drag", "start": {"x": 7, "y": 8}, "end": {"x": 9, "y": 10}},
         {"type": "drag", "from_x": 7.0, "from_y": 8.0, "to_x": 9.0, "to_y": 10.0,
          "duration_ms": 300, "button": "left"}),
        ({"type": "type", "text": "你好 hello"}, {"type": "type", "text": "你好 hello"}),
        ({"type": "key", "keycode": 36, "modifiers": ["cmd"]},
         {"type": "key", "keycode": 36, "modifiers": ["cmd"]}),
        ({"type": "key", "key": "return"}, {"type": "key", "key": "return"}),
        ({"type": "hotkey", "accelerator": "cmd+space"},
         {"type": "hotkey", "accelerator": "cmd+space"}),
        ({"type": "hotkey", "key": "tab", "modifiers": "cmd+shift"},
         {"type": "hotkey", "key": "tab", "modifiers": ["cmd", "shift"]}),
        ({"type": "scroll", "dx": 1, "dy": -2, "x": 10, "y": 20},
         {"type": "scroll", "dx": 1.0, "dy": -2.0, "x": 10.0, "y": 20.0}),
        ({"type": "open_app", "bundle_id": "com.apple.Safari"},
         {"type": "open_app", "bundle_id": "com.apple.Safari"}),
        ({"type": "ax_press", "element_id": "e1"}, {"type": "ax_press", "element_id": "e1"}),
        ({"type": "ax_set_value", "element_id": "e2", "text": "abc"},
         {"type": "ax_set_value", "element_id": "e2", "text": "abc"}),
        ({"type": "wait", "ms": 50}, {"type": "wait", "ms": 50}),
    ]
    try:
        for index, (action, expected) in enumerate(cases):
            res = backend.execute(action, epoch=index + 1)
            assert res["ok"], (action, res)
            assert res["native_action"] == expected
            assert res["result"]["action"] == expected["type"]
    finally:
        backend.close()

    exec_reqs = [r for r in _requests(log) if r["type"] == "exec"]
    assert len(exec_reqs) == len(cases)
    assert exec_reqs[0]["params"]["action"] == cases[0][1]
    assert exec_reqs[0]["params"]["epoch"] == 1
    assert exec_reqs[-1]["params"]["epoch"] == len(cases)


def test_epoch_cancel_rejects_stale_and_notifies_daemon(tmp_path, monkeypatch):
    backend, log = _make_backend(tmp_path, monkeypatch)
    try:
        assert backend.execute({"type": "wait", "ms": 1}, epoch=5)["ok"]
        stale = backend.execute({"type": "wait", "ms": 1}, epoch=3)
        assert not stale["ok"]
        assert stale["error"]["code"] == "cancelled"
        assert len([r for r in _requests(log) if r["type"] == "exec"]) == 1

        cancelled = backend.cancel(epoch=5)
        assert cancelled["ok"]
        cancel_reqs = [r for r in _requests(log) if r["type"] == "cancel"]
        assert cancel_reqs[-1]["params"]["epoch"] == 5

        assert not backend.execute({"type": "wait", "ms": 1}, epoch=5)["ok"]
        assert backend.execute({"type": "wait", "ms": 1}, epoch=6)["ok"]

        rpc_cancelled = backend.execute({"type": "click", "x": 12345, "y": 0}, epoch=7)
        assert not rpc_cancelled["ok"]
        assert rpc_cancelled["error"]["code"] == "cancelled"
    finally:
        backend.close()


def test_permission_denied_is_structured(tmp_path, monkeypatch):
    perms = dict(GRANTED, accessibility="denied", post_events="denied")
    backend, log = _make_backend(tmp_path, monkeypatch, permissions=perms)
    try:
        res = backend.execute({"type": "click", "x": 10, "y": 20}, epoch=1)
        assert not res["ok"]
        assert res["error"]["code"] == "permission_denied"
        assert set(res["error"]["missing"]) == {"accessibility", "post_events"}
        assert res["error"]["permissions"]["accessibility"] == "denied"
        assert res["error"]["hints"]
        assert "open " in res["error"]["hints"][0]["command"]
        # No exec should have been sent when permissions are missing.
        assert [r for r in _requests(log) if r["type"] == "exec"] == []

        ax = backend.execute({"type": "ax_press", "element_id": "e1"})
        assert not ax["ok"] and ax["error"]["code"] == "permission_denied"
        # wait does not require input permissions and is still allowed
        assert backend.execute({"type": "wait", "ms": 1})["ok"]
    finally:
        backend.close()


def test_rpc_permission_denied_is_structured(tmp_path, monkeypatch):
    backend, _log = _make_backend(tmp_path, monkeypatch)
    try:
        res = backend.execute({"type": "click", "x": 999, "y": 0}, epoch=1)
        assert not res["ok"]
        assert res["error"]["code"] == "permission_denied"
        assert res["error"]["message"] == "rpc denied"
    finally:
        backend.close()


def test_timeout_restarts_daemon(tmp_path, monkeypatch):
    backend, _log = _make_backend(tmp_path, monkeypatch, timeout_s=0.5, sleep_once=True)
    try:
        timed_out = backend.execute({"type": "click", "x": 42, "y": 0}, epoch=1)
        assert not timed_out["ok"]
        assert timed_out["error"]["code"] == "timeout"
        assert backend.restarts == 1

        # New daemon process responds normally; the sleep marker prevents another timeout.
        ok = backend.execute({"type": "click", "x": 42, "y": 0}, epoch=2)
        assert ok["ok"], ok
    finally:
        backend.close()


def test_invalid_actions_return_structured_error(tmp_path, monkeypatch):
    backend, log = _make_backend(tmp_path, monkeypatch)
    invalid = [
        {"type": "bogus"},
        {"type": "click", "y": 1},
        {"type": "click", "x": "a", "y": 1},
        {"type": "click", "x": 1, "y": 1, "button": "side"},
        {"type": "drag", "from_x": 1, "from_y": 2, "to_x": 3},
        {"type": "type"},
        {"type": "key"},
        {"type": "hotkey"},
        {"type": "open_app"},
        {"type": "ax_press"},
        {"type": "ax_set_value", "element_id": "e1"},
        {"type": "wait", "ms": -5},
        {"type": ""},
        "not-an-object",
    ]
    try:
        for action in invalid:
            res = backend.execute(action)  # type: ignore[arg-type]
            assert not res["ok"], action
            assert res["error"]["code"] == "invalid_request"
        assert [r for r in _requests(log) if r["type"] == "exec"] == []
    finally:
        backend.close()


def test_to_native_action_rejects_non_dict():
    with pytest.raises(ValueError):
        to_native_action("click")  # type: ignore[arg-type]


def test_daemon_client_reports_missing_binary(tmp_path):
    with pytest.raises(Exception) as ei:
        MacOSDaemonClient(tmp_path / "missing", timeout_s=0.1)
    assert "not found" in str(ei.value)
