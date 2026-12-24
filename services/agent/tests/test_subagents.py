import asyncio
import json

import pytest
from PIL import Image

from services.agent.epoch import EpochManager
from services.agent.llm import LLMClient, LLMConfig
from services.agent.real_loop import DeepSeekPlanner, Observation, RealObserver
from services.agent.subagents import (
    DEFAULT_TEAM,
    SubAgentCoordinator,
    compact_reports,
    report_to_line,
    validate_report,
)


def _fake_llm(handler):
    return LLMClient(LLMConfig(fake=True, api_key="test", base_url="fake://test", fake_handler=handler))


def _observation(tmp_path, *, with_video=False):
    shot = tmp_path / "shot.png"
    Image.new("RGB", (64, 36), (40, 60, 80)).save(shot)
    obs = Observation(
        screenshot_path=str(shot),
        width=64,
        height=36,
        ax={"app_name": "Calculator", "elements": [{"element_id": "e1", "role": "AXButton", "title": "7"}]},
        summary={"app_name": "Calculator", "elements": [{"element_id": "e1", "role": "AXButton", "title": "7"}]},
        elapsed_ms=1.0,
    )
    if with_video:
        strip = tmp_path / "strip.png"
        Image.new("RGB", (80, 40), (90, 90, 90)).save(strip)
        obs.video = {
            "summary": "最近 4.0s 连续视频（本地小模型 2.0fps 采样 8 帧，检测到 2 次变化）；t=-1.0s click 变化2% 区域:右上；距上次变化 0.2s，当前意图=click",
            "timeline": [{"t": -1.0, "change": 0.02, "intent": "click", "region": "右上"}],
            "strip_path": str(strip),
        }
        obs.video_strip_path = str(strip)
    return obs


def test_validate_report_and_helpers():
    report = validate_report({
        "findings": "屏幕上有一个计算器窗口",
        "suggested_actions": [{"type": "click", "x": 1, "y": 2}, {"type": "bogus"}, "x"],
        "confidence": 0.9,
        "risk": "low",
    })
    assert report["findings"].startswith("屏幕上")
    assert report["suggested_actions"] == [{"type": "click", "x": 1, "y": 2}]
    assert report["confidence"] == 0.9
    assert report["risk"] == "low"
    with pytest.raises(ValueError):
        validate_report({})
    line = report_to_line({"role": "ax_scout", "ok": True, "findings": "找到按钮"})
    assert "ax_scout" in line and "找到按钮" in line
    failed = report_to_line({"role": "vision_scout", "ok": False, "error": "timeout"})
    assert "失败" in failed
    compact = compact_reports([{"role": "ax_scout", "ok": True, "findings": "x" * 900, "confidence": 0.5}])
    assert len(compact[0]["findings"]) <= 400


def test_subagent_team_runs_all_roles_in_parallel_with_fake_llm():
    seen_roles = []

    def handler(messages, thinking):
        system = messages[0]["content"]
        for role in DEFAULT_TEAM:
            if role in system:
                seen_roles.append(role)
                return {"findings": f"{role} 报告", "suggested_actions": [], "confidence": 0.8}
        if "risk_scout" in system or "验收与风险员" in system:
            seen_roles.append("risk_scout")
            return {"findings": "风险审查完成", "suggested_actions": [], "confidence": 0.7, "risk": "low", "task_looks_done": False}
        return {"findings": "unknown", "suggested_actions": [], "confidence": 0.1}

    async def scenario():
        events = []
        coordinator = SubAgentCoordinator(_fake_llm(handler), max_concurrency=4, deadline_s=5.0,
                                          on_report=events.append)
        try:
            reports = await coordinator.run_team(
                "打开计算器算 12*34",
                ax_summary={"app_name": "Finder", "elements": [{"element_id": "e1", "role": "AXButton", "title": "计算器"}]},
                images=[],
                video_summary="最近 3s 无变化",
                history=[],
                step=1,
            )
        finally:
            await coordinator.close()
        assert len(reports) == len(DEFAULT_TEAM)
        assert all(r["ok"] for r in reports)
        assert {r["role"] for r in reports} == set(DEFAULT_TEAM)
        assert len(events) == len(DEFAULT_TEAM)
        assert coordinator.pool.stats.max_concurrency_observed >= 2

    asyncio.run(scenario())


def test_deepseek_planner_spawns_team_and_includes_reports_in_lead_prompt(tmp_path):
    calls = {"lead": 0, "workers": []}
    lead_prompts = []

    def handler(messages, thinking):
        system = messages[0]["content"]
        if "You control a macOS desktop" in system:
            calls["lead"] += 1
            content = messages[1]["content"]
            text = content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))
            lead_prompts.append(text)
            return {"done": False, "reason": "点数字键", "actions": [{"type": "key", "key": "1"}]}
        for role in list(DEFAULT_TEAM) + ["finder"]:
            if role in system:
                calls["workers"].append(role)
                return {"findings": f"{role}: 建议未发现异常", "suggested_actions": [], "confidence": 0.75}
        return {"findings": "fallback", "suggested_actions": [], "confidence": 0.2}

    async def scenario():
        planner = DeepSeekPlanner(client=_fake_llm(handler), subagents=True)
        try:
            obs = _observation(tmp_path, with_video=True)
            token = EpochManager().start_run("t1")
            plan = await planner.plan("计算 12*34", obs, [], token)
        finally:
            await planner.close()
        return plan, lead_prompts

    plan, lead_prompts = asyncio.run(scenario())
    assert calls["lead"] == 1
    assert set(calls["workers"]) == set(DEFAULT_TEAM)
    assert plan["actions"] == [{"type": "key", "key": "1"}]
    assert len(plan["worker_reports"]) == len(DEFAULT_TEAM)
    lead_payload = json.loads(lead_prompts[0])
    assert len(lead_payload["worker_reports"]) == len(DEFAULT_TEAM)
    assert "连续视频" in lead_payload["video_timeline"]
    # vision_scout receives the images (strip + current screenshot)
    assert "video_timeline_events" in lead_payload


def test_planner_and_subagents_isolate_future_prediction_text(tmp_path):
    """P1-3：即使旧适配器把预测文本拼进 summary，也不能进入 lead/worker 上下文。"""
    prompts: list[str] = []

    def handler(messages, thinking):
        system = messages[0]["content"]
        content = messages[1]["content"]
        text = content if isinstance(content, str) else "".join(
            p.get("text", "") for p in content if isinstance(p, dict)
        )
        prompts.append(text)
        if "You control a macOS desktop" in system:
            return {"done": False, "reason": "继续观察", "actions": [{"type": "key", "key": "1"}]}
        for role in DEFAULT_TEAM:
            if role in system:
                return {"findings": f"{role} 正常", "suggested_actions": [], "confidence": 0.7}
        return {"findings": "fallback", "suggested_actions": [], "confidence": 0.2}

    async def scenario():
        planner = DeepSeekPlanner(client=_fake_llm(handler), subagents=True)
        try:
            obs = _observation(tmp_path, with_video=True)
            pred = (
                "预测1s后：change=disappear component=dialog intent=dismiss "
                "约0.30s conf=0.96 unc=0.10（影子模式，仅参考，不执行动作）"
            )
            base = obs.video["summary"]
            obs.video["summary"] = f"{base}；{pred}"
            history = [{
                "step": 1,
                "observation": {"video": {"summary": f"按需 FIM：画面无明显变化；{pred}"}},
                "actions": [],
                "verify": {"pass": False, "reason": "未见变化"},
            }]
            token = EpochManager().start_run("t-p13")
            await planner.plan("检查弹窗", obs, history, token)
            # 清理只发生在提示上下文，不改原始观察/历史。
            assert "预测1s后" in obs.video["summary"]
            assert "预测1s后" in history[0]["observation"]["video"]["summary"]
        finally:
            await planner.close()

    asyncio.run(scenario())
    assert len(prompts) >= 1 + len(DEFAULT_TEAM)
    joined = "\n".join(prompts)
    assert "预测1s后" not in joined
    assert "change=disappear" not in joined and "conf=0.96" not in joined
    lead_prompt = next(p for p in prompts if '"worker_reports"' in p)
    lead_payload = json.loads(lead_prompt)
    assert "连续视频" in lead_payload["video_timeline"]
    assert "预测1s后" not in lead_payload["video_timeline"]
    hist_summary = lead_payload["history"][0]["observation"]["video"]["summary"]
    assert hist_summary == "按需 FIM：画面无明显变化"
    assert any("连续视频" in p and "预测1s后" not in p for p in prompts)


def test_deepseek_planner_lead_can_request_extra_ad_hoc_subagents(tmp_path):
    state = {"lead_calls": 0, "custom_calls": 0}
    lead_prompts = []

    def handler(messages, thinking):
        system = messages[0]["content"]
        if "You control a macOS desktop" in system:
            state["lead_calls"] += 1
            content = messages[1]["content"]
            text = content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))
            lead_prompts.append(text)
            if state["lead_calls"] == 1:
                return {"spawn": [{"role": "finder", "goal": "找出搜索框在哪"}], "actions": [], "done": False}
            return {"done": False, "reason": "已找到搜索框并点击", "actions": [{"type": "click", "x": 10, "y": 20}]}
        if "finder" in system:
            state["custom_calls"] += 1
            return {"findings": "搜索框在右上角 (900, 40)", "suggested_actions": [{"type": "click", "x": 900, "y": 40}], "confidence": 0.85}
        return {"findings": f"角色报告", "suggested_actions": [], "confidence": 0.5}

    async def scenario():
        planner = DeepSeekPlanner(client=_fake_llm(handler), subagents=True)
        try:
            obs = _observation(tmp_path)
            token = EpochManager().start_run("t2")
            plan = await planner.plan("在设置里搜索", obs, [], token)
        finally:
            await planner.close()
        return plan

    plan = asyncio.run(scenario())
    assert state["lead_calls"] == 2
    assert state["custom_calls"] == 1
    assert plan["actions"] == [{"type": "click", "x": 10, "y": 20}]
    roles = {r["role"] for r in plan["worker_reports"]}
    assert "finder" in roles and "ax_scout" in roles
    second_payload = json.loads(lead_prompts[1])
    assert any(r["role"] == "finder" for r in second_payload["worker_reports"])


def test_real_observer_attaches_video_digest_and_planner_sends_strip_image(tmp_path):
    class FakeScreen:
        def __init__(self):
            self.last_result = None

        def capture(self, **kwargs):
            self.last_result = {"width": 64, "height": 36, "path": str(tmp_path / "obs.png")}
            img = Image.new("RGB", (64, 36), (10, 20, 30))
            img.save(tmp_path / "obs.png")
            return img

    class FakeVideo:
        def __init__(self, strip_path):
            self.strip_path = strip_path
            self.calls = 0

        def digest(self, strip_path=None):
            self.calls += 1
            Image.new("RGB", (48, 24), (5, 5, 5)).save(strip_path)
            return {"summary": "最近 3.0s 连续视频：检测到 1 次变化", "frames": 6, "changes": 1,
                    "duration_s": 3.0, "timeline": [], "strip_path": str(strip_path)}

    video = FakeVideo(tmp_path / "v-strip.png")
    observer = RealObserver(FakeScreen(), screenshot_dir=tmp_path / "shots", include_base64=True, video=video)
    obs = observer.observe(run_id="r1", step=1, phase="pre")
    assert obs.video is not None
    assert obs.video["strip_path"].endswith("r1-video-strip-01-pre.png")
    assert obs.video_strip_path and (tmp_path / "shots" / "r1-video-strip-01-pre.png").is_file()

    captured = []

    def handler(messages, thinking):
        content = messages[1]["content"]
        parts = content if isinstance(content, list) else []
        captured.append(parts)
        return {"done": True, "reason": "done", "actions": []}

    async def scenario():
        planner = DeepSeekPlanner(client=_fake_llm(handler), subagents=False)
        token = EpochManager().start_run("r2")
        await planner.plan("看看屏幕", obs, [], token)

    asyncio.run(scenario())
    parts = captured[0]
    image_parts = [p for p in parts if p.get("type") == "image_url"]
    assert len(image_parts) == 2  # video strip first, current screenshot last
    text_parts = [p.get("text", "") for p in parts if p.get("type") == "text"]
    assert any("video_timeline" in t for t in text_parts)