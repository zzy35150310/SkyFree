import stat
import sys
from pathlib import Path

import pytest

from services.agent.adapters.native import NativeClient
from services.agent.general_runner import TaskVerifier
from services.agent.overlay import OverlayClient
from services.agent.verifier import VerifyResult


def _script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


ECHO_ARGV = f"""#!{sys.executable}
import json, sys
print(json.dumps({{"id": "a", "ok": True, "result": {{"argv": sys.argv[1:]}}}}), flush=True)
for line in sys.stdin:
    break
"""


def test_native_client_adds_daemon_for_skyfree_binary(tmp_path, monkeypatch):
    binary = _script(tmp_path / "SkyFree", ECHO_ARGV)
    monkeypatch.delenv("THUNDER_AGENTD_ARGS", raising=False)
    client = NativeClient(binary=binary)
    try:
        assert client.args == ["--daemon"]
    finally:
        client.close()


def test_native_client_respects_env_args(tmp_path, monkeypatch):
    binary = _script(tmp_path / "SkyFree", ECHO_ARGV)
    monkeypatch.setenv("THUNDER_AGENTD_ARGS", "--daemon --foo")
    client = NativeClient(binary=binary)
    try:
        assert client.args == ["--daemon", "--foo"]
    finally:
        client.close()


def test_overlay_client_uses_daemon_args(tmp_path, monkeypatch):
    binary = _script(tmp_path / "SkyFree", ECHO_ARGV)
    monkeypatch.delenv("THUNDER_AGENTD_ARGS", raising=False)
    overlay = OverlayClient(binary=binary)
    try:
        assert overlay.client.args == ["--daemon"]
    finally:
        overlay.close()


class _Obs:
    def __init__(self, summary):
        self.summary = summary


def _obs(app_name="计算器", bundle="com.apple.calculator", texts=(), window="计算器"):
    elements = [{"role": "AXStaticText", "value": t} for t in texts]
    return _Obs({"app_name": app_name, "bundle_id": bundle, "window_title": window, "elements": elements})


def test_verifier_rejects_zero_action_done():
    res = TaskVerifier().verify(
        "打开计算器",
        _obs(),
        {"plan": {"evidence": "计算器"}, "actions_executed": 0},
    )
    assert isinstance(res, VerifyResult)
    assert res.passed is False
    assert "未执行任何动作" in res.reason


def test_verifier_checks_open_app_and_evidence():
    res = TaskVerifier().verify(
        "打开计算器",
        _obs(),
        {"plan": {"evidence": "计算器"}, "actions_executed": 1},
    )
    assert res.passed is True


def test_verifier_rejects_wrong_app():
    res = TaskVerifier().verify(
        "打开备忘录",
        _obs(),
        {"plan": {"evidence": "备忘录"}, "actions_executed": 1},
    )
    assert res.passed is False
    assert "备忘录" in res.reason


def test_verifier_checks_typed_text_and_calc():
    res = TaskVerifier().verify(
        "在备忘录里输入“SkyFree 测试成功”",
        _obs(app_name="备忘录", bundle="com.apple.Notes", texts=["SkyFree 测试成功"], window="备忘录"),
        {"plan": {"evidence": "SkyFree 测试成功"}, "actions_executed": 2},
    )
    assert res.passed is True

    res = TaskVerifier().verify(
        "打开计算器并计算 56*78",
        _obs(texts=["4,368"]),
        {"plan": {}, "actions_executed": 3},
    )
    assert res.passed is True  # "4,368" normalized to 4368
    res = TaskVerifier().verify(
        "打开计算器并计算 56*78",
        _obs(texts=["4368"]),
        {"plan": {}, "actions_executed": 3},
    )
    assert res.passed is True


def test_verifier_requires_evidence_when_no_heuristic():
    res = TaskVerifier().verify(
        "整理一下桌面",
        _obs(),
        {"plan": {}, "actions_executed": 1},
    )
    assert res.passed is False
    assert "证据" in res.reason
