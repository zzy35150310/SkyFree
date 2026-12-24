"""安卓助手（PWA 移动端本地服务）测试：静态资源、健康检查、聊天接口、离线模式与路径安全。"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from services.mobile.server import MobileAssistantApp, create_server


@pytest.fixture()
def running_server():
    seen = []

    def fake_chat(message, session):
        seen.append((message, session))
        return {"ok": True, "reply": f"echo: {message}", "model": "fake", "errors": []}

    app = MobileAssistantApp(chat_fn=fake_chat)
    server = create_server("127.0.0.1", 0, app=app, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base, seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.headers, resp.read()


def _post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_serves_pwa_shell_and_manifest(running_server):
    base, _ = running_server
    status, headers, body = _get(base + "/")
    assert status == 200 and "SkyFree 安卓助手" in body.decode("utf-8")
    assert "text/html" in headers.get("Content-Type", "")
    status, _, manifest_raw = _get(base + "/manifest.webmanifest")
    manifest = json.loads(manifest_raw)
    assert status == 200 and manifest["display"] == "standalone"
    assert manifest["name"] == "SkyFree 安卓助手"
    assert any(i["sizes"] == "192x192" for i in manifest["icons"])
    status, _, html = _get(base + "/")
    assert b"serverInput" in html and b"\xe6\x9c\x8d\xe5\x8a\xa1\xe5\x99\xa8" in html
    status, _, js = _get(base + "/app.js")
    assert status == 200 and b"/api/chat" in js
    assert b"skyfree-api-base-v1" in js and b"/api/health" in js
    status, _, sw = _get(base + "/sw.js")
    assert status == 200 and b"skyfree-mobile-v1" in sw
    status, headers, icon = _get(base + "/icons/icon-192.png")
    assert status == 200 and icon[:8] == b"\x89PNG\r\n\x1a\n"
    assert headers.get("X-Content-Type-Options") == "nosniff"


def test_health_and_chat_api(running_server):
    base, seen = running_server
    status, _, raw = _get(base + "/api/health")
    health = json.loads(raw)
    assert status == 200 and health["ok"] is True
    assert health["service"] == "skyfree-mobile"
    assert health["fim"]["model"] == "fim-predictor-1.1-250k"
    assert health["fim"]["tier"] == "250k"
    assert health["fim"]["checkpoint_ready"] is True
    assert health["fim"]["onnx_ready"] is True
    assert health["fim"]["shadow_mode"] is True
    assert health["fim"]["predictor_may_execute"] is False

    status, data = _post(base + "/api/chat", {"message": "你好", "session": "phone"})
    assert status == 200 and data["ok"] is True
    assert data["reply"] == "echo: 你好" and data["model"] == "fake"
    assert seen == [("你好", "phone")]


def test_chat_validation_and_unknown_api(running_server):
    base, _ = running_server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(base + "/api/chat", {"message": "   "})
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(base + "/api/chat", {"message": "x" * 5000})
    assert exc.value.code == 400
    req = urllib.request.Request(base + "/api/chat", data=b"not-json", method="POST",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(base + "/api/nope")
    assert exc.value.code == 404


def test_offline_mode_uses_local_canned_reply():
    app = MobileAssistantApp(offline=True)
    res = app.chat("你是谁？")
    assert res["ok"] is True and res["model"] == "canned"
    assert "SkyFree" in res["reply"]


def test_static_path_traversal_blocked(running_server):
    base, _ = running_server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(base + "/..%2F..%2Fetc%2Fpasswd")
    assert exc.value.code in (403, 404)