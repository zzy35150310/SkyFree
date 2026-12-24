"""Sub-agent team spawned by the lead planner model.

The lead (big) model does not do all the reading itself.  For every planning
round it can fan out a small pool of specialist sub-agents that run in parallel
on the cheap non-thinking model:

  * ``ax_scout``     – mines the Accessibility tree for target elements
  * ``vision_scout`` – looks at the live screenshot and locates targets
  * ``motion_scout`` – reads the continuous-video timeline from the local
                       small model (what changed, is it still loading)
  * ``risk_scout``   – checks completion / risky actions against history

Each worker returns a compact JSON report.  The lead merges the reports into
the final action plan; it may also request extra ad-hoc sub-agents via a
``"spawn"`` field, which the coordinator runs and feeds back for a second pass.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from .llm import LLMClient, user_message_with_images
from .workers.pool import WorkerPool, WorkerResult

from runtime.fim_runtime_api import (
    strip_future_prediction_from_context,
    strip_future_prediction_from_summary,
)

__all__ = [
    "DEFAULT_TEAM",
    "SubAgentCoordinator",
    "compact_reports",
    "validate_report",
    "report_to_line",
]

DEFAULT_TEAM = ("ax_scout", "vision_scout", "motion_scout", "risk_scout")

_REPORT_SCHEMA_HINT = (
    'Reply with ONLY a JSON object: {"findings": "<short Chinese summary>", '
    '"suggested_actions": [<0-3 action objects using the same action protocol as the lead>], '
    '"confidence": <0..1>}'
)

_ROLE_PROMPTS: dict[str, str] = {
    "ax_scout": (
        "你是并行子智能体 ax_scout（无障碍树侦察员）。只根据给定的 AX 摘要寻找与任务相关的控件："
        "element_id、role、title、frame。不要编造 element_id。"
        "如果摘要为空或没有相关元素，就直说。动作只允许用协议里的类型"
        "（click/ax_press/ax_set_value/type/key/open_app/wait）。" + _REPORT_SCHEMA_HINT
    ),
    "vision_scout": (
        "你是并行子智能体 vision_scout（视觉侦察员）。你看当前屏幕截图，"
        "用简短中文描述：当前前台应用/窗口、与任务相关的目标在画面哪个位置（给像素坐标或归一化 0-1 坐标）、"
        "屏幕上有没有弹窗/菜单/输入框需要先处理。若附带了连续视频抽帧条，可参考其中的运动趋势。"
        + _REPORT_SCHEMA_HINT
    ),
    "motion_scout": (
        "你是并行子智能体 motion_scout（连续视频分析员）。输入是本地小模型对最近几秒连续视频的压缩时间线"
        "（每帧的变化比例、区域、意图标签）。判断：画面是否仍在加载/动画中，最近的变化更像点击、输入还是切屏，"
        "此刻是否适合立刻执行动作；给出等待或直接行动的建议。" + _REPORT_SCHEMA_HINT
    ),
    "risk_scout": (
        "你是并行子智能体 risk_scout（验收与风险员）。对照用户任务、已执行动作历史（history）和当前观察，判断："
        "任务看起来是否已经完成（task_looks_done）、下一步是否有风险（发送/删除/支付/安装/系统设置 → risk=high），"
        "以及验收应该看什么现象。" + _REPORT_SCHEMA_HINT
        .replace('"confidence"', '"risk": "low|medium|high", "task_looks_done": true/false, "confidence"')
    ),
}

_COMPACT_ROLE_PROMPTS: dict[str, str] = {
    "ax_scout": (
        "你是桌面子智能体 ax_scout。根据简短 AX 摘要，用一句话中文说出与任务相关的控件(element_id)，"
        "最多给 2 个建议动作。只输出 JSON: {\"findings\":\"...\",\"suggested_actions\":[],\"confidence\":0.7}"
    ),
    "vision_scout": (
        "你是桌面子智能体 vision_scout（本地小模型不能读图）。根据任务与文字线索保守判断下一步。"
        "只输出 JSON: {\"findings\":\"...\",\"suggested_actions\":[],\"confidence\":0.5}"
    ),
    "motion_scout": (
        "你是桌面子智能体 motion_scout。根据连续视频时间线，用一句话判断画面是否稳定、是否在加载。"
        "只输出 JSON: {\"findings\":\"...\",\"suggested_actions\":[],\"confidence\":0.7}"
    ),
    "risk_scout": (
        "你是桌面子智能体 risk_scout。判断任务是否已完成、下一步有无风险。"
        "只输出 JSON: {\"findings\":\"...\",\"risk\":\"low\",\"task_looks_done\":false,\"suggested_actions\":[],\"confidence\":0.6}"
    ),
}

_REPORT_ACTIONS_WHITELIST = {
    "open_app", "type", "key", "hotkey", "click", "double_click", "right_click",
    "ax_press", "ax_set_value", "wait", "scroll", "drag", "move",
}


def validate_report(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize a worker reply; raise ValueError on unusable payloads."""
    if not isinstance(data, dict):
        raise ValueError("report must be a JSON object")
    findings = data.get("findings")
    if findings is None:
        findings = data.get("summary") or data.get("report") or ""
    findings = str(findings).strip()
    if not findings and not data.get("suggested_actions"):
        raise ValueError("report has no findings")
    actions_raw = data.get("suggested_actions") or []
    actions: list[dict[str, Any]] = []
    if isinstance(actions_raw, list):
        for a in actions_raw[:3]:
            if isinstance(a, dict) and a.get("type") in _REPORT_ACTIONS_WHITELIST:
                actions.append(a)
    try:
        confidence = float(data.get("confidence", 0.5))
    except Exception:
        confidence = 0.5
    report: dict[str, Any] = {
        "findings": findings[:600],
        "suggested_actions": actions,
        "confidence": max(0.0, min(1.0, confidence)),
    }
    for key in ("risk", "task_looks_done"):
        if key in data:
            report[key] = data[key]
    return report


def _trim_ax(ax_summary: Any, max_elements: int = 40) -> Any:
    if not isinstance(ax_summary, dict):
        return ax_summary
    trimmed = dict(ax_summary)
    elements = trimmed.get("elements")
    if isinstance(elements, list):
        trimmed["elements"] = elements[:max_elements]
    elif isinstance(elements, int):
        trimmed["element_count"] = elements
    return trimmed


def _trim_history(history: Sequence[dict[str, Any]], limit: int = 2) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in list(history or [])[-limit:]:
        if not isinstance(entry, dict):
            continue
        verify = entry.get("verify") or {}
        out.append(
            {
                "step": entry.get("step"),
                "actions": entry.get("actions"),
                "verify": {
                    "pass": verify.get("pass"),
                    "reason": str(verify.get("reason") or "")[:160],
                } if isinstance(verify, dict) else None,
            }
        )
    return out


@dataclass
class _Task:
    role: str
    goal: str | None = None


class SubAgentCoordinator:
    """Run a team of specialist sub-agents in parallel via the WorkerPool."""

    def __init__(
        self,
        llm: LLMClient | None,
        *,
        team: Iterable[str] = DEFAULT_TEAM,
        max_concurrency: int = 4,
        deadline_s: float = 30.0,
        on_report: Callable[[dict[str, Any]], None] | None = None,
        history_limit: int = 2,
        ax_max_elements: int = 40,
        compact: bool = False,
    ) -> None:
        self.llm = llm
        self.team = [r for r in team if r in _ROLE_PROMPTS]
        self.on_report = on_report
        self.compact = bool(compact)
        self.history_limit = 0 if self.compact else int(history_limit)
        self.ax_max_elements = 12 if self.compact else int(ax_max_elements)
        self.pool: WorkerPool | None = (
            WorkerPool(
                max_concurrency=max(1, int(max_concurrency)),
                default_deadline_s=float(deadline_s),
                llm=llm,
            )
            if llm is not None
            else None
        )
        self.stats: dict[str, Any] = {}

    def available(self) -> bool:
        return self.pool is not None and self.llm is not None

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()

    # ---- public API --------------------------------------------------------
    async def run_team(
        self,
        task: str,
        *,
        ax_summary: Any,
        images: Sequence[Any] = (),
        video_summary: str | None = None,
        history: Sequence[dict[str, Any]] = (),
        step: int = 1,
    ) -> list[dict[str, Any]]:
        tasks = [_Task(role=role) for role in self.team]
        return await self._run(task, tasks, ax_summary=ax_summary, images=images,
                               video_summary=video_summary, history=history, step=step)

    async def spawn(
        self,
        specs: Sequence[dict[str, Any]],
        task: str,
        *,
        ax_summary: Any,
        images: Sequence[Any] = (),
        video_summary: str | None = None,
        history: Sequence[dict[str, Any]] = (),
        step: int = 1,
    ) -> list[dict[str, Any]]:
        tasks: list[_Task] = []
        for spec in list(specs)[:6]:
            if not isinstance(spec, dict):
                continue
            role = str(spec.get("role") or "helper")
            if role in _ROLE_PROMPTS:
                tasks.append(_Task(role=role, goal=str(spec.get("goal") or "") or None))
            else:
                goal = str(spec.get("goal") or spec.get("task") or "").strip()
                if goal:
                    tasks.append(_Task(role=role, goal=goal))
        if not tasks:
            return []
        return await self._run(task, tasks, ax_summary=ax_summary, images=images,
                               video_summary=video_summary, history=history, step=step)

    # ---- internals ---------------------------------------------------------
    async def _run(
        self,
        task: str,
        tasks: Sequence[_Task],
        *,
        ax_summary: Any,
        images: Sequence[Any],
        video_summary: str | None,
        history: Sequence[dict[str, Any]],
        step: int,
    ) -> list[dict[str, Any]]:
        if not self.available():
            return []
        assert self.pool is not None
        # P1-3：子智能体同样不能看到 Predictor 的未来预测文本（含历史摘要）。
        video_summary = strip_future_prediction_from_summary(video_summary)
        if self.compact and isinstance(video_summary, str) and len(video_summary) > 240:
            video_summary = video_summary[:240]
        context = {
            "task": task,
            "step": step,
            "ax_summary": _trim_ax(ax_summary, self.ax_max_elements),
            "video_timeline": video_summary,
            "history": strip_future_prediction_from_context(_trim_history(history, self.history_limit)),
        }
        if self.compact:
            context.pop("history", None)
            task_goal = ""
            if isinstance(task, str) and len(task) > 160:
                context["task"] = task[:160]
            _ = task_goal
        image_list = [p for p in images if p is not None]
        coros = [
            self._ask(t, context, image_list) for t in tasks
        ]
        results = await _gather(coros)
        reports: list[dict[str, Any]] = []
        for task_spec, res in zip(tasks, results):
            report = self._report_from_result(task_spec, res)
            reports.append(report)
            if self.on_report is not None:
                try:
                    self.on_report(report)
                except Exception:
                    pass
        self.stats = {
            "workers": len(reports),
            "ok": sum(1 for r in reports if r.get("ok")),
            "max_concurrency_observed": self.pool.stats.max_concurrency_observed,
            "timed_out": self.pool.stats.timed_out,
        }
        return reports

    async def _ask(self, task_spec: _Task, context: dict[str, Any], images: list[Any]) -> WorkerResult:
        assert self.pool is not None
        role = task_spec.role
        if self.compact and role in _COMPACT_ROLE_PROMPTS:
            system = _COMPACT_ROLE_PROMPTS[role]
        elif role in _ROLE_PROMPTS:
            system = _ROLE_PROMPTS[role]
        else:
            system = (
                f"你是并行子智能体 {role}。目标：{task_spec.goal or '协助主智能体完成用户任务'}。"
                "只做只读分析并给出简短建议，不要假设自己已经执行了动作。" + _REPORT_SCHEMA_HINT
            )
        payload = dict(context)
        if task_spec.goal:
            payload["goal"] = task_spec.goal
        # Role-specific context trimming: each scout only sees what it needs.
        if role == "ax_scout":
            payload.pop("video_timeline", None)
        elif role == "vision_scout":
            payload.pop("ax_summary", None)
        elif role == "motion_scout":
            for key in ("ax_summary", "history"):
                payload.pop(key, None)
        text = json.dumps(payload, ensure_ascii=False)
        if role == "vision_scout" and images:
            # Current screenshot is the last image; optionally the strip before it.
            message = user_message_with_images(text, images[-2:])
        else:
            if role == "vision_scout":
                text = text + "\n（当前模型不能读图：请只根据文字线索给出保守判断，并在 findings 里说明没看到截图。）"
            message = {"role": "user", "content": text}
        llm_cfg = getattr(self.llm, "config", None)
        if getattr(llm_cfg, "provider", "") == "ollama" and "qwen3" in str(getattr(llm_cfg, "model", "")).lower():
            system += "\n/no_think"
        messages = [{"role": "system", "content": system}, message]
        return await self.pool.submit_llm(
            messages,
            validator=validate_report,
            thinking=False,
            dedupe=True,
        )

    @staticmethod
    def _report_from_result(task_spec: _Task, res: WorkerResult) -> dict[str, Any]:
        if res.ok and isinstance(res.value, dict):
            report = dict(res.value)
            report.update({"role": task_spec.role, "ok": True, "worker_id": res.worker_id,
                           "elapsed_s": round(res.elapsed_s, 2)})
            meta = res.meta or {}
            if meta.get("usage"):
                report["usage"] = meta["usage"]
            if meta.get("cost_usd") is not None:
                report["cost_usd"] = meta["cost_usd"]
            if task_spec.goal:
                report["goal"] = task_spec.goal
            return report
        return {
            "role": task_spec.role,
            "ok": False,
            "error": res.error or "worker failed",
            "timed_out": bool(res.timed_out),
            "worker_id": res.worker_id,
            "elapsed_s": round(res.elapsed_s, 2),
        }


async def _gather(coros: list[Any]) -> list[WorkerResult]:
    import asyncio

    return list(await asyncio.gather(*coros))


def compact_reports(reports: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shrink reports before putting them into the lead's prompt."""
    out: list[dict[str, Any]] = []
    for r in reports or []:
        if not isinstance(r, dict):
            continue
        if not r.get("ok", True):
            out.append({"role": r.get("role"), "ok": False, "error": str(r.get("error") or "")[:120]})
            continue
        item: dict[str, Any] = {
            "role": r.get("role"),
            "findings": str(r.get("findings") or "")[:400],
            "confidence": r.get("confidence"),
        }
        if r.get("suggested_actions"):
            item["suggested_actions"] = r["suggested_actions"][:3]
        for key in ("risk", "task_looks_done", "goal"):
            if r.get(key) is not None:
                item[key] = r[key]
        out.append(item)
    return out


def report_to_line(report: dict[str, Any]) -> str:
    """One-line human-readable summary for CLI / UI activity feed."""
    role = report.get("role", "?")
    if not report.get("ok", True):
        return f"[subagent] {role} 失败: {report.get('error', 'unknown')}"
    bits = [f"[subagent] {role} ✓ {report.get('findings', '')}"]
    if report.get("suggested_actions"):
        bits.append("建议=" + json.dumps(report["suggested_actions"], ensure_ascii=False))
    if report.get("risk"):
        bits.append(f"risk={report['risk']}")
    return " ".join(bits)