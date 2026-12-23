import json
import stat
import sys
from pathlib import Path

import pytest

from services.agent.mcp_server import MCPServer, TOOLS, DaemonClient, find_daemon_binary

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)

FAKE_DAEMON = f"""#!{sys.executable}
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    p = req.get("params") or {{}}
    if t == "permissions":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"accessibility": "granted"}}}}), flush=True)
    elif t == "capture":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"base64": "{TINY_PNG_B64}", "mime": "image/png", "width": 1, "height": 1}}}}), flush=True)
    elif t == "ax_snapshot":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"elements": [{{"id": "e1", "role": "AXWindow"}}]}}}}), flush=True)
    elif t == "exec":
        action = p.get("action") or {{}}
        if action.get("type") == "click" and action.get("x") == 999:
            print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "action_failed", "message": "boom"}}}}), flush=True)
        else:
            print(json.dumps({{"id": rid, "ok": True, "result": {{"action": action.get("type"), "method": "fake"}}}}), flush=True)
    else:
        print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "unknown", "message": t}}}}), flush=True)
"""


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture()
def server(tmp_path):
    script = _write_script(tmp_path / "fake-daemon", FAKE_DAEMON)
    client = DaemonClient(binary=script, timeout_s=10.0)
    srv = MCPServer(client)
    yield srv
    client.close()


def _call(srv, name, args=None, rid=1):
    return srv.handle(
        {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "tools/call",
            "params": {"name": name, "arguments": args or {}},
        }
    )


def test_initialize_and_list(server):
    init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "skyfree"
    assert "tools" in init["result"]["capabilities"]
    listed = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"screenshot", "ax_snapshot", "click", "type_text", "open_app"} <= names
    assert len(listed["result"]["tools"]) == len(TOOLS)


def test_notification_has_no_response(server):
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_permissions_and_screenshot(server):
    res = _call(server, "permissions")
    assert "granted" in res["result"]["content"][0]["text"]
    shot = _call(server, "screenshot", {"display": 0})
    types = [c["type"] for c in shot["result"]["content"]]
    assert types == ["text", "image"]
    assert shot["result"]["content"][1]["mimeType"] == "image/png"


def test_ax_snapshot(server):
    res = _call(server, "ax_snapshot", {"max_nodes": 10})
    data = json.loads(res["result"]["content"][0]["text"])
    assert data["elements"][0]["role"] == "AXWindow"


def test_click_and_error(server):
    ok = _call(server, "click", {"x": 5, "y": 6})
    data = json.loads(ok["result"]["content"][0]["text"])
    assert data["action"] == "click"
    bad = _call(server, "click", {"x": 999, "y": 0})
    assert bad["result"]["isError"] is True


def test_unknown_tool_is_error(server):
    res = _call(server, "nope", {})
    assert res["result"]["isError"] is True


def test_unknown_method_returns_jsonrpc_error(server):
    res = server.handle({"jsonrpc": "2.0", "id": 9, "method": "bogus"})
    assert res["error"]["code"] == -32601


def test_fim_predict_tool_runs_through_stdio_handler(server):
    class FakePredictor:
        def __init__(self):
            self.calls = 0
            self.images = []

        def observe(self, image, *, dt=1.0):
            self.calls += 1
            self.images.append(image)
            return {"arch": "fim_predictor_1.0_smoke", "change_type": "none",
                    "component": "unknown", "intent": "idle", "confidence": 0.7,
                    "time_to_change": 1.0, "history_frames": self.calls}

    fake = FakePredictor()
    server.predictor = fake
    res = _call(server, "fim_predict", {"frames": 2, "interval_ms": 0})
    data = json.loads(res["result"]["content"][0]["text"])
    assert data["frames_captured"] == 2
    assert data["result"]["intent"] == "idle" and data["result"]["history_frames"] == 2
    assert fake.calls == 2 and len(fake.images) == 2
    assert res["result"].get("isError") is not True


def test_find_daemon_missing():
    with pytest.raises(FileNotFoundError):
        find_daemon_binary("/nonexistent/thunder-agentd")
