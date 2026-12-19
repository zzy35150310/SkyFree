import json
import stat
import sys
from pathlib import Path

import pytest

from services.agent.overlay import (
    OverlayClient,
    OverlayError,
    make_arrow,
    make_box,
    make_dot,
    make_label,
    validate_annotation,
)


class FakeClient:
    def __init__(self):
        self.calls = []
        self.fail = None

    def request(self, type, params=None, *, timeout_s=None, **kwargs):
        self.calls.append((type, params))
        if self.fail is not None:
            raise self.fail
        if type == "overlay_show":
            return {"ok": True, "count": len((params or {}).get("annotations", []))}
        if type == "overlay_clear":
            return {"ok": True}
        if type in ("overlay_cursor", "overlay_cursor_animate", "overlay_cursors_clear"):
            return {"ok": True}
        raise AssertionError(f"unexpected type {type}")

    def close(self):
        pass


FAKE_DAEMON = f"""#!{sys.executable}
import json, os, sys
log_path = os.environ.get("FAKE_OVERLAY_LOG")
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    params = req.get("params") or {{}}
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"type": t, "params": params}}) + "\\n")
    if t == "overlay_show":
        if not isinstance(params.get("annotations"), list):
            print(json.dumps({{"id": rid, "ok": False, "error": {{"code": "invalid_request", "message": "bad annotations"}}}}), flush=True)
        else:
            print(json.dumps({{"id": rid, "ok": True, "result": {{"ok": True, "count": len(params["annotations"])}}}}), flush=True)
    elif t == "overlay_clear":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"ok": True}}}}), flush=True)
    elif t in ("overlay_cursor", "overlay_cursor_animate", "overlay_cursors_clear"):
        print(json.dumps({{"id": rid, "ok": True, "result": {{"ok": True}}}}), flush=True)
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


def test_builders():
    box = make_box(10, 20, 100, 50, "Click")
    assert box == {
        "kind": "box", "x": 10.0, "y": 20.0, "width": 100.0, "height": 50.0, "label": "Click"
    }
    arrow = make_arrow(1, 2, 3, 4)
    assert arrow["kind"] == "arrow" and arrow["from_x"] == 1.0 and arrow["to_y"] == 4.0
    label = make_label(5, 6, "Hello")
    assert label["text"] == "Hello"
    dot = make_dot(7, 8, radius=5, label="dot")
    assert dot["radius"] == 5.0 and dot["label"] == "dot"


def test_builder_validation():
    with pytest.raises(OverlayError):
        make_box(0, 0, 0, 10)
    with pytest.raises(OverlayError):
        make_box(0, 0, 10, -1)
    with pytest.raises(OverlayError):
        make_box(float("nan"), 0, 10, 10)
    with pytest.raises(OverlayError):
        make_box(True, 0, 10, 10)
    with pytest.raises(OverlayError):
        make_label(0, 0, "   ")
    with pytest.raises(OverlayError):
        make_dot(0, 0, radius=0)
    with pytest.raises(OverlayError):
        make_arrow(float("inf"), 0, 1, 1)


def test_validate_annotation_aliases_and_errors():
    box = validate_annotation({"kind": "BOX", "x": 1, "y": 2, "w": 3, "h": 4})
    assert box["kind"] == "box" and box["width"] == 3.0
    arrow = validate_annotation({"kind": "arrow", "fromX": 0, "fromY": 0, "toX": 5, "toY": 5})
    assert arrow["to_x"] == 5.0
    label = validate_annotation({"kind": "label", "x": 0, "y": 0, "label": "hi"})
    assert label["text"] == "hi"
    with pytest.raises(OverlayError):
        validate_annotation({"kind": "circle"})
    with pytest.raises(OverlayError):
        validate_annotation({"kind": "box", "x": 0, "y": 0, "width": 1})
    with pytest.raises(OverlayError):
        validate_annotation("not a dict")


def test_show_and_clear_with_fake_client():
    fake = FakeClient()
    client = OverlayClient(client=fake)
    result = client.show_annotations(
        [
            client.box(10, 20, 100, 50, "Click"),
            client.arrow(200, 200, 110, 70),
            client.label(20, 90, "Do this"),
        ],
        duration_ms=3000,
    )
    assert result == {"ok": True, "count": 3}
    assert fake.calls[0][0] == "overlay_show"
    params = fake.calls[0][1]
    assert params["duration_ms"] == 3000
    assert [a["kind"] for a in params["annotations"]] == ["box", "arrow", "label"]
    assert client.clear() == {"ok": True}
    assert fake.calls[1] == ("overlay_clear", None)


def test_show_validation_does_not_call_daemon():
    fake = FakeClient()
    client = OverlayClient(client=fake)
    with pytest.raises(OverlayError):
        client.show_annotations([{"kind": "box", "x": 0, "y": 0, "width": 0, "height": 1}])
    with pytest.raises(OverlayError):
        client.show_annotations("nope")
    with pytest.raises(OverlayError):
        client.show_annotations([client.dot(1, 2)], duration_ms=-1)
    with pytest.raises(OverlayError):
        client.show_annotations([client.dot(1, 2)], duration_ms=True)
    assert fake.calls == []


def test_daemon_roundtrip_with_fake_daemon(tmp_path, monkeypatch):
    log_path = tmp_path / "params.jsonl"
    monkeypatch.setenv("FAKE_OVERLAY_LOG", str(log_path))
    fake_daemon = _write_script(tmp_path / "fake-agentd", FAKE_DAEMON)
    client = OverlayClient(binary=fake_daemon)
    try:
        res = client.show_annotations(
            [client.box(1, 2, 30, 40, "hi"), client.dot(5, 6)],
            duration_ms=1500,
        )
        assert res == {"ok": True, "count": 2}
        assert client.clear() == {"ok": True}
    finally:
        client.close()
    logged = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert logged[0]["type"] == "overlay_show"
    assert logged[0]["params"]["duration_ms"] == 1500
    assert len(logged[0]["params"]["annotations"]) == 2
    assert logged[1]["type"] == "overlay_clear"


def test_missing_daemon_reports_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("THUNDER_AGENTD_BIN", str(tmp_path / "does-not-exist"))
    monkeypatch.setenv("THUNDER_AGENTD", str(tmp_path / "does-not-exist"))
    with pytest.raises(OverlayError) as excinfo:
        OverlayClient(binary=tmp_path / "does-not-exist")
    assert "not found" in str(excinfo.value).lower()


def test_cursor_helpers_and_rpcs():
    from services.agent.overlay import make_cursor

    cursor = make_cursor(10, 20, label="SkyFree", color="cyan")
    assert cursor["kind"] == "cursor" and cursor["label"] == "SkyFree"
    fake = FakeClient()
    client = OverlayClient(client=fake)
    assert client.show_cursor(10, 20, label="SkyFree", color="cyan") == {"ok": True}
    assert fake.calls[-1][0] == "overlay_cursor"
    assert fake.calls[-1][1]["label"] == "SkyFree"
    assert client.animate_cursor([(0, 0), (10, 10), (20, 30)], duration_ms=200, label="SkyFree") == {"ok": True}
    assert fake.calls[-1][0] == "overlay_cursor_animate"
    assert len(fake.calls[-1][1]["points"]) == 3
    assert client.clear_cursors() == {"ok": True}
    assert fake.calls[-1][0] == "overlay_cursors_clear"
    with pytest.raises(OverlayError):
        client.animate_cursor([])
