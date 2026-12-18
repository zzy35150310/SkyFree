from __future__ import annotations

from pathlib import Path

from PIL import Image

from evals.runner.asserters import AssertionContext, run_assertion, run_assertions
from evals.runner.mock_env import MockEnvironment


def test_file_asserter(tmp_path: Path) -> None:
    target = tmp_path / "notes" / "a.txt"
    target.parent.mkdir(parents=True)
    target.write_text("你好 Thunder\n第二行", encoding="utf-8")
    ctx = AssertionContext(root=tmp_path)
    assert run_assertion(
        {"type": "file", "path": "notes/a.txt", "contains": ["你好", "第二行"], "regex": r"^你好"},
        ctx,
    ).passed
    assert not run_assertion(
        {"type": "file", "path": "notes/a.txt", "equals": "other"}, ctx
    ).passed
    assert run_assertion(
        {"type": "file", "path": "notes/missing.txt", "exists": False}, ctx
    ).passed
    assert not run_assertion(
        {"type": "file", "path": "notes/a.txt", "not_contains": "Thunder"}, ctx
    ).passed
    assert not run_assertion({"type": "file", "path": "notes/missing.txt"}, ctx).passed


def test_ax_asserter_mock_and_injection(tmp_path: Path) -> None:
    env = MockEnvironment(tmp_path / "sandbox", {"seed_ax": []})
    env.apply({"op": "fill_field", "app": "Safari", "label": "关键词", "value": "雷神"})
    ctx = AssertionContext(root=env.root, mock=env)
    assert run_assertion(
        {"type": "ax", "query": {"app": "Safari", "role": "AXTextField", "title": "关键词", "value": "雷神"}},
        ctx,
    ).passed
    assert not run_assertion(
        {"type": "ax", "query": {"app": "Safari", "title": "不存在"}}, ctx
    ).passed
    assert run_assertion(
        {"type": "ax", "query": {"app": "Safari", "title": "不存在"}, "exists": False}, ctx
    ).passed

    def fake_query(query, timeout):
        return [{"app": "Notes", "role": "AXNote", "title": "t", "value": "v"}]

    ctx2 = AssertionContext(root=tmp_path, ax_query_fn=fake_query)
    assert run_assertion(
        {"type": "ax", "query": {"app": "Notes", "value_contains": "v"}}, ctx2
    ).passed


def test_defaults_asserter(tmp_path: Path) -> None:
    env = MockEnvironment(
        tmp_path / "sandbox",
        {"seed_defaults": {"Apple Global Domain:AppleInterfaceStyle": "Light"}},
    )
    ctx = AssertionContext(root=env.root, mock=env)
    assert run_assertion(
        {"type": "defaults", "domain": "Apple Global Domain", "key": "AppleInterfaceStyle", "equals": "Light"},
        ctx,
    ).passed
    assert not run_assertion(
        {"type": "defaults", "domain": "Apple Global Domain", "key": "AppleInterfaceStyle", "equals": "Dark"},
        ctx,
    ).passed
    env.apply({"op": "set_defaults", "domain": "Apple Global Domain", "key": "AppleInterfaceStyle", "value": "Dark"})
    assert run_assertion(
        {"type": "defaults", "domain": "Apple Global Domain", "key": "AppleInterfaceStyle", "equals": "Dark"},
        ctx,
    ).passed
    assert run_assertion(
        {"type": "defaults", "domain": "d", "key": "k", "exists": False}, ctx
    ).passed

    ctx2 = AssertionContext(root=tmp_path, defaults_runner=lambda d, k, t: (0, "1\n", ""))
    assert run_assertion(
        {"type": "defaults", "domain": "d", "key": "k", "equals": True}, ctx2
    ).passed


def test_server_asserter(tmp_path: Path) -> None:
    env = MockEnvironment(tmp_path / "sandbox", {"seed_servers": {}})
    env.apply(
        {
            "op": "upload",
            "url": "https://api.example.com/upload",
            "payload": {"note": "ok"},
        }
    )
    ctx = AssertionContext(root=env.root, mock=env)
    assert run_assertion(
        {
            "type": "server",
            "url": "https://api.example.com/upload",
            "status": 200,
            "json_contains": {"ok": True, "payload": {"note": "ok"}},
        },
        ctx,
    ).passed
    assert run_assertion(
        {"type": "server", "url": "https://api.example.com/missing", "reachable": False},
        ctx,
    ).passed
    assert not run_assertion(
        {"type": "server", "url": "https://api.example.com/upload", "status": 500}, ctx
    ).passed

    ctx2 = AssertionContext(
        root=tmp_path, http_getter=lambda url, timeout: (200, '{"hello": "world"}')
    )
    assert run_assertion(
        {"type": "server", "url": "http://x", "json_contains": {"hello": "world"}}, ctx2
    ).passed


def test_screenshot_asserter(tmp_path: Path) -> None:
    env = MockEnvironment(tmp_path / "sandbox", {})
    env.apply(
        {
            "op": "screenshot",
            "width": 2880,
            "height": 1800,
            "scale": 2,
            "display_count": 2,
        }
    )
    ctx = AssertionContext(root=env.root, mock=env)
    results = run_assertions(
        [
            {
                "type": "screenshot",
                "width": 2880,
                "height": 1800,
                "scale": 2,
                "display_count": 2,
                "not_blank": True,
            },
            {
                "type": "screenshot",
                "region_color": {
                    "x": 400,
                    "y": 250,
                    "w": 100,
                    "h": 100,
                    "rgb": [220, 220, 230],
                    "tolerance": 15,
                },
            },
        ],
        ctx,
    )
    assert all(r.passed for r in results), [r.reason for r in results]
    assert not run_assertion({"type": "screenshot", "width": 100}, ctx).passed

    ctx2 = AssertionContext(
        root=tmp_path,
        screenshot_provider=lambda: Image.new("RGB", (640, 480), (255, 255, 255)),
        display_info_fn=lambda: {"scale": 1, "display_count": 1},
    )
    assert not run_assertion({"type": "screenshot", "not_blank": True}, ctx2).passed
    assert run_assertion({"type": "screenshot", "width": 640, "scale": 1}, ctx2).passed


def test_unknown_assertion_type(tmp_path: Path) -> None:
    res = run_assertion({"type": "nope"}, AssertionContext(root=tmp_path))
    assert not res.passed
    assert "unknown assertion type" in res.reason
