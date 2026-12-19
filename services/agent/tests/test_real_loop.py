import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from services.agent.adapters.macos import MacOSScreenBackend
from services.agent.adapters.macos_exec import MacOSActionBackend, MacOSDaemonClient
from services.agent.orchestrator import Budget
from services.agent.real_loop import (
    AXVerifier,
    DeepSeekPlanner,
    DeepSeekPlannerUnavailable,
    RealLoop,
    RealObserver,
    ScriptedPlanner,
    calc_script,
    normalize_ax_text,
    summarize_ax,
)

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)

GRANTED = {
    "accessibility": "granted",
    "screen_recording": "granted",
    "post_events": "granted",
    "input_monitoring": "granted",
    "microphone": "granted",
}

FAKE_AX_DEFAULT = {
    "pid": 123,
    "app_name": "计算器",
    "bundle_id": "com.apple.calculator",
    "truncated": False,
    "elements": [
        {"id": "e1", "role": "AXApplication", "title": "计算器", "depth": 0},
        {"id": "e2", "role": "AXWindow", "title": "计算器", "depth": 1},
        {"id": "e3", "role": "AXStaticText", "value": "\u200e408", "depth": 7},
        {"id": "e4", "role": "AXButton", "description": "7", "actions": ["AXPress"], "depth": 6},
    ],
}

FAKE_DAEMON_TEMPLATE = """#!__PYTHON__
import base64, json, os, sys

TINY = "__TINY_PNG_B64__"
log_path = os.environ.get("FAKE_DAEMON_LOG")
perms = json.loads(os.environ.get("FAKE_PERMISSIONS", "{}"))
ax_snapshot = json.loads(os.environ.get("FAKE_AX_JSON", "{}"))
ax_after = os.environ.get("FAKE_AX_AFTER")

def record(obj):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\\n")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    t = req.get("type")
    params = req.get("params") or {}
    record({"type": t, "params": params})
    if t == "ping":
        print(json.dumps({"id": rid, "ok": True, "result": {"pong": True}}), flush=True)
    elif t == "permissions":
        print(json.dumps({"id": rid, "ok": True, "result": perms}), flush=True)
    elif t == "capture":
        data = base64.b64decode(TINY)
        path = params.get("path")
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data)
            result = {"path": path, "width": 1, "height": 1, "display": 0, "mime": "image/png"}
        else:
            result = {"base64": TINY, "width": 1, "height": 1, "display": 0, "mime": "image/png"}
        print(json.dumps({"id": rid, "ok": True, "result": result}), flush=True)
    elif t == "ax_snapshot":
        print(json.dumps({"id": rid, "ok": True, "result": ax_snapshot}), flush=True)
    elif t == "exec":
        action = params.get("action") or {}
        if ax_after is not None and action.get("type") == "key" and action.get("key") == "return":
            for element in ax_snapshot.get("elements") or []:
                if element.get("role") == "AXStaticText" and element.get("value"):
                    element["value"] = ax_after
                    break
        if action.get("type") == "ax_set_value":
            for element in ax_snapshot.get("elements") or []:
                if element.get("id") == action.get("element_id"):
                    element["value"] = action.get("text", "")
        if action.get("type") == "click" and action.get("x") == 999:
            print(json.dumps({"id": rid, "ok": False, "error": {"code": "action_failed", "message": "boom"}}), flush=True)
        else:
            print(json.dumps({"id": rid, "ok": True, "result": {"action": action.get("type"), "method": "fake", "elapsed_ms": 0.1}}), flush=True)
    elif t == "cancel":
        epoch = params.get("epoch", 0)
        print(json.dumps({"id": rid, "ok": True, "result": {"cancelled": True, "epoch": int(epoch) + 1}}), flush=True)
    elif t == "shutdown":
        print(json.dumps({"id": rid, "ok": True, "result": {"ok": True}}), flush=True)
        break
    else:
        print(json.dumps({"id": rid, "ok": False, "error": {"code": "unknown", "message": str(t)}}), flush=True)
"""


def _write_daemon(tmp_path: Path) -> Path:
    body = (
        FAKE_DAEMON_TEMPLATE.replace("__PYTHON__", sys.executable)
        .replace("__TINY_PNG_B64__", TINY_PNG_B64)
    )
    script = tmp_path / "fake-daemon"
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    # Warm the executable so macOS first-run validation does not hit short RPC timeouts.
    subprocess.run(
        [str(script)],
        input=json.dumps({"id": "warm", "type": "shutdown"}) + "\n",
        text=True,
        capture_output=True,
        timeout=10,
        env={**os.environ, "FAKE_AX_JSON": json.dumps(FAKE_AX_DEFAULT), "FAKE_PERMISSIONS": json.dumps(GRANTED)},
    )
    return script


def _make_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ax: dict[str, Any] | None = None,
    ax_after: str | None = None,
) -> tuple[MacOSDaemonClient, MacOSActionBackend, MacOSScreenBackend, Path]:
    script = _write_daemon(tmp_path)
    log = tmp_path / "daemon-requests.jsonl"
    monkeypatch.setenv("FAKE_DAEMON_LOG", str(log))
    monkeypatch.setenv("FAKE_PERMISSIONS", json.dumps(GRANTED))
    monkeypatch.setenv("FAKE_AX_JSON", json.dumps(ax if ax is not None else FAKE_AX_DEFAULT))
    if ax_after is not None:
        monkeypatch.setenv("FAKE_AX_AFTER", ax_after)
    else:
        monkeypatch.delenv("FAKE_AX_AFTER", raising=False)
    client = MacOSDaemonClient(script, timeout_s=3.0, max_restarts=0)
    action_backend = MacOSActionBackend(client=client, permission_cache_s=0)
    screen_backend = MacOSScreenBackend(client=client)
    return client, action_backend, screen_backend, log


def _requests(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_loop(
    tmp_path: Path,
    *,
    screen_backend: MacOSScreenBackend,
    action_backend: MacOSActionBackend,
    client: MacOSDaemonClient,
    planner: Any,
    verifier: Any = None,
    budget: Budget | None = None,
    on_event: Any = None,
    max_verify_failures: int = 10,
) -> tuple[RealLoop, Path]:
    log_path = tmp_path / "events.jsonl"
    observer = RealObserver(
        screen_backend,
        ax_client=client,
        screenshot_dir=tmp_path / "shots",
    )
    loop = RealLoop(
        observer=observer,
        planner=planner,
        executor=action_backend,
        verifier=verifier,
        budget=budget or Budget(max_steps=10),
        event_log_path=log_path,
        on_event=on_event,
        max_verify_failures=max_verify_failures,
    )
    return loop, log_path


def test_scripted_planner_real_loop_calc_pass(tmp_path, monkeypatch):
    before = json.loads(json.dumps(FAKE_AX_DEFAULT))
    for element in before["elements"]:
        if element.get("role") == "AXStaticText" and element.get("value"):
            element["value"] = "\u200e0"
            break
    client, action_backend, screen_backend, daemon_log = _make_env(
        tmp_path, monkeypatch, ax=before, ax_after="\u200e408"
    )
    try:
        verifier = AXVerifier(app_bundle="com.apple.calculator", value_equals="408")
        loop, log_path = _make_loop(
            tmp_path,
            screen_backend=screen_backend,
            action_backend=action_backend,
            client=client,
            planner=ScriptedPlanner(calc_script()),
            verifier=verifier,
        )
        outcome = asyncio.run(loop.run("打开计算器，计算 12*34 并验证结果为 408", run_id="calc-test"))
    finally:
        client.close()

    assert outcome.status == "done"
    assert outcome.passed is True
    assert outcome.verify is not None and outcome.verify.passed
    assert "408" in outcome.verify.reason or outcome.verify.passed
    assert outcome.steps == 2
    assert outcome.actions_executed == 6

    events = _read_events(log_path)
    types = [e["type"] for e in events]
    for expected in ("run_started", "observe", "plan", "action", "verify", "run_done"):
        assert expected in types
    assert types[0] == "run_started"
    assert types[-1] == "run_done"
    observe_events = [e for e in events if e["type"] == "observe"]
    assert len(observe_events) == 4  # pre/post for two steps
    assert all(e["payload"]["screenshot_path"] for e in observe_events)
    for e in observe_events:
        shot = Path(e["payload"]["screenshot_path"])
        assert shot.is_file()
        summary = e["payload"]["ax_summary"]
        assert summary["bundle_id"] == "com.apple.calculator"
        assert summary["window_title"] == "计算器"
    final_summary = observe_events[-1]["payload"]["ax_summary"]
    assert any(el.get("value") == "408" for el in final_summary["elements"])
    action_events = [e for e in events if e["type"] == "action"]
    assert [e["payload"]["action"]["type"] for e in action_events] == [
        "open_app", "wait", "key", "type", "key", "wait",
    ]
    assert all(e["payload"]["result"]["ok"] for e in action_events)
    verify_events = [e for e in events if e["type"] == "verify"]
    assert verify_events[-1]["payload"]["pass"] is True

    exec_actions = [r["params"]["action"] for r in _requests(daemon_log) if r["type"] == "exec"]
    assert [a["type"] for a in exec_actions] == ["open_app", "wait", "key", "type", "key", "wait"]
    assert exec_actions[0]["bundle_id"] == "com.apple.calculator"
    assert exec_actions[3]["text"] == "12*34"


def test_ax_verifier_pass_fail_and_textedit():
    calc_snap = {
        "bundle_id": "com.apple.calculator",
        "app_name": "计算器",
        "elements": [
            {"id": "e1", "role": "AXStaticText", "value": "\u200e408"},
        ],
    }
    assert normalize_ax_text("\u200e408") == "408"
    verifier = AXVerifier(app_bundle="com.apple.calculator", value_equals="408")
    res = verifier.verify("calc", {"ax": calc_snap})
    assert res.passed is True

    wrong = {
        "bundle_id": "com.apple.calculator",
        "app_name": "计算器",
        "elements": [{"id": "e1", "role": "AXStaticText", "value": "\u200e409"}],
    }
    res = verifier.verify("calc", {"ax": wrong})
    assert res.passed is False
    assert "408" in res.reason

    other_app = {
        "bundle_id": "com.apple.TextEdit",
        "app_name": "TextEdit",
        "elements": [{"id": "e1", "role": "AXTextArea", "value": "408"}],
    }
    res = verifier.verify("calc", {"ax": other_app})
    assert res.passed is False
    assert "com.apple.calculator" in res.reason

    text = "Thunder Agent 真实闭环验证"
    textedit_snap = {
        "bundle_id": "com.apple.TextEdit",
        "app_name": "TextEdit",
        "elements": [{"id": "e1", "role": "AXTextArea", "value": text}],
    }
    tv = AXVerifier(app_bundle="com.apple.TextEdit", text_contains=text)
    assert tv.verify("textedit", {"ax": textedit_snap}).passed is True
    missing = {
        "bundle_id": "com.apple.TextEdit",
        "app_name": "TextEdit",
        "elements": [{"id": "e1", "role": "AXTextArea", "value": "something else"}],
    }
    assert tv.verify("textedit", {"ax": missing}).passed is False

    empty = AXVerifier(app_bundle="com.apple.calculator")
    assert empty.verify("calc", {"ax": {}}).passed is False

    summary = summarize_ax(FAKE_AX_DEFAULT)
    assert summary["app_name"] == "计算器"
    assert summary["window_title"] == "计算器"
    assert any(el.get("value") == "408" for el in summary["elements"])


def test_verify_failure_marks_failed(tmp_path, monkeypatch):
    client, action_backend, screen_backend, _ = _make_env(tmp_path, monkeypatch)
    try:
        verifier = AXVerifier(app_bundle="com.apple.calculator", value_equals="999")
        loop, log_path = _make_loop(
            tmp_path,
            screen_backend=screen_backend,
            action_backend=action_backend,
            client=client,
            planner=ScriptedPlanner([{"type": "wait", "ms": 1}, {"type": "wait", "ms": 1}]),
            verifier=verifier,
            max_verify_failures=1,
        )
        outcome = asyncio.run(loop.run("expect 999"))
    finally:
        client.close()
    assert outcome.status == "failed"
    assert outcome.passed is False
    events = _read_events(log_path)
    assert any(e["type"] == "verify" and e["payload"]["pass"] is False for e in events)
    assert events[-1]["type"] == "run_done"
    assert events[-1]["payload"]["status"] == "failed"


def test_budget_exceeded(tmp_path, monkeypatch):
    client, action_backend, screen_backend, _ = _make_env(tmp_path, monkeypatch)
    try:
        loop, log_path = _make_loop(
            tmp_path,
            screen_backend=screen_backend,
            action_backend=action_backend,
            client=client,
            planner=ScriptedPlanner(
                [{"type": "wait", "ms": 1}, {"type": "wait", "ms": 1}, {"type": "wait", "ms": 1}]
            ),
            verifier=AXVerifier(app_bundle="com.apple.calculator", value_equals="999"),
            budget=Budget(max_steps=2),
        )
        outcome = asyncio.run(loop.run("too many steps"))
    finally:
        client.close()
    assert outcome.status == "budget_exceeded"
    assert outcome.steps == 2
    assert outcome.actions_executed == 2
    events = _read_events(log_path)
    assert any(e["type"] == "budget_exceeded" and e["payload"]["kind"] == "steps" for e in events)
    assert events[-1]["type"] == "run_done"
    assert events[-1]["payload"]["status"] == "budget_exceeded"


@pytest.mark.parametrize(
    "action",
    [
        {"type": "shell.run", "command": "rm -rf /"},
        {"type": "file.delete", "path": "~/Desktop/important.txt"},
    ],
)
def test_dangerous_action_rejected_by_policy(tmp_path, monkeypatch, action):
    client, action_backend, screen_backend, daemon_log = _make_env(tmp_path, monkeypatch)
    try:
        loop, log_path = _make_loop(
            tmp_path,
            screen_backend=screen_backend,
            action_backend=action_backend,
            client=client,
            planner=ScriptedPlanner([action]),
            verifier=AXVerifier(app_bundle="com.apple.calculator", value_equals="408"),
        )
        outcome = asyncio.run(loop.run("dangerous"))
    finally:
        client.close()
    assert outcome.status == "policy_denied"
    assert outcome.actions_executed == 0
    assert outcome.error and "policy" in outcome.error
    events = _read_events(log_path)
    action_events = [e for e in events if e["type"] == "action"]
    assert len(action_events) == 1
    result = action_events[0]["payload"]["result"]
    assert result["ok"] is False
    assert result["error_code"] == "policy_denied"
    assert result["decision"]["level"] in ("DENY", "CONFIRM_EXPLICIT", "CONFIRM_COUNTDOWN")
    # The dangerous action must never reach the daemon exec RPC.
    assert [r for r in _requests(daemon_log) if r["type"] == "exec"] == []


def test_cancel_stops_loop_and_emits_events(tmp_path, monkeypatch):
    client, action_backend, screen_backend, _ = _make_env(tmp_path, monkeypatch)
    holder: dict[str, Any] = {}

    def on_event(event: dict[str, Any]) -> None:
        if event["type"] == "action" and "loop" in holder:
            holder["cancelled"] = holder["loop"].cancel()

    try:
        loop, log_path = _make_loop(
            tmp_path,
            screen_backend=screen_backend,
            action_backend=action_backend,
            client=client,
            planner=ScriptedPlanner(calc_script()),
            verifier=AXVerifier(app_bundle="com.apple.calculator", value_equals="408"),
            on_event=on_event,
        )
        holder["loop"] = loop
        outcome = asyncio.run(loop.run("cancel me"))
    finally:
        client.close()
    assert holder.get("cancelled") is True
    assert outcome.status == "cancelled"
    assert outcome.passed is False
    events = _read_events(log_path)
    types = [e["type"] for e in events]
    assert "run_cancelled" in types
    assert types[-1] == "run_done"
    assert events[-1]["payload"]["status"] == "cancelled"
    assert outcome.actions_executed == 1


def test_ax_selector_resolution_and_textedit_loop(tmp_path, monkeypatch):
    text = "Thunder Agent 真实闭环验证"
    ax = {
        "pid": 456,
        "app_name": "文本编辑",
        "bundle_id": "com.apple.TextEdit",
        "elements": [
            {"id": "e1", "role": "AXApplication", "title": "文本编辑"},
            {"id": "e2", "role": "AXWindow", "title": "未命名"},
            {"id": "e4", "role": "AXTextArea", "value": "", "focused": True},
        ],
    }
    client, action_backend, screen_backend, _ = _make_env(tmp_path, monkeypatch, ax=ax)
    try:
        loop, log_path = _make_loop(
            tmp_path,
            screen_backend=screen_backend,
            action_backend=action_backend,
            client=client,
            planner=ScriptedPlanner(
                [{"type": "ax_set_value", "element_id": "@role=AXTextArea", "text": text}]
            ),
            verifier=AXVerifier(app_bundle="com.apple.TextEdit", text_contains=text),
        )
        outcome = asyncio.run(loop.run("textedit"))
    finally:
        client.close()
    assert outcome.status == "done"
    assert outcome.passed is True
    events = _read_events(log_path)
    action_event = next(e for e in events if e["type"] == "action")
    assert action_event["payload"]["action"]["element_id"] == "e4"
    assert action_event["payload"]["action"]["selector"] == "@role=AXTextArea"


def test_deepseek_planner_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("SKYFREE_DISABLE_CONFIG", "1")
    with pytest.raises(DeepSeekPlannerUnavailable) as excinfo:
        DeepSeekPlanner()
    message = str(excinfo.value)
    assert "DEEPSEEK_API_KEY" in message
    assert "ScriptedPlanner" in message

    fallback = ScriptedPlanner([{"type": "wait", "ms": 1}])
    planner = DeepSeekPlanner(fallback_planner=fallback)
    assert planner.available() is False
    assert planner.last_error and "DEEPSEEK_API_KEY" in planner.last_error

    async def run_plan():
        from services.agent.epoch import EpochToken

        token = EpochToken(run_id="r", epoch=1)
        obs = type("Obs", (), {"summary": {}, "screenshot_path": None, "screenshot_base64": None})()
        return await planner.plan("task", obs, [], token)

    plan = asyncio.run(run_plan())
    assert plan["actions"] == [{"type": "wait", "ms": 1}]
    assert plan["done"] is False
