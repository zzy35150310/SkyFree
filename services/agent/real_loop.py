"""Real end-to-end observe -> plan -> act -> verify loop on macOS.

Unlike the mock pipeline this module talks to the real ``thunder-agentd``
daemon: screenshots come from ``MacOSScreenBackend.capture()``, the UI state is
read from the ``ax_snapshot`` RPC, actions are executed through
``MacOSActionBackend.execute()`` and acceptance is decided from AX state by
``AXVerifier`` instead of trusting an ``ok`` flag.

Every run writes a JSONL event log containing ``run_started`` / ``observe`` /
``plan`` / ``action`` / ``verify`` / ``run_done`` events with screenshot paths,
AX summaries, actions, results and elapsed times.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import math
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .adapters.base import ActionBackend, ScreenBackend
from .epoch import EpochCancelled, EpochManager, EpochToken
from .llm import LLMClient, LLMConfig, LLMError, user_message_with_images
from .orchestrator import Budget, BudgetExceeded, BudgetLedger
from .policy.engine import ActionRequest, Decision, PolicyEngine, RiskLevel
from .verifier import VerifyResult

from runtime.fim_runtime_api import (
    strip_future_prediction_from_context,
    strip_future_prediction_from_summary,
)

__all__ = [
    "AXVerifier",
    "DeepSeekPlanner",
    "DeepSeekPlannerUnavailable",
    "Observation",
    "RealEventLogger",
    "RealLoop",
    "RealObserver",
    "RealRunOutcome",
    "ScriptedPlanner",
    "calc_script",
    "normalize_ax_text",
    "summarize_ax",
    "textedit_script",
]

# Desktop actions mapped onto the policy engine's action vocabulary.
# Anything not listed is evaluated with its raw action type (fail-closed).
POLICY_ACTION_MAP: dict[str, str] = {
    "open_app": "focus",
    "openapp": "focus",
    "ax_press": "click",
    "axpress": "click",
    "ax_set_value": "type",
    "axsetvalue": "type",
    "type": "type",
    "type_text": "type",
    "key": "key",
    "hotkey": "key",
    "click": "click",
    "double_click": "click",
    "right_click": "click",
    "scroll": "scroll",
    "wait": "wait",
    "observe": "observe",
    "screenshot": "screenshot",
}

_BIDI_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
_NOISE_ROLES = {"AXGroup", "AXSplitGroup", "AXScrollArea"}


def normalize_ax_text(value: Any) -> str:
    """Strip bidi/zero-width marks and collapse whitespace from AX text."""
    if value is None:
        return ""
    text = _BIDI_RE.sub("", str(value))
    return re.sub(r"\s+", " ", text).strip()


def _element_texts(snapshot: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for element in snapshot.get("elements") or []:
        if not isinstance(element, dict):
            continue
        for key in ("value", "title", "description"):
            text = normalize_ax_text(element.get(key))
            if text:
                texts.append(text)
    return texts


def _center(frame: Any) -> list[float] | None:
    if not isinstance(frame, dict):
        return None
    try:
        x = float(frame.get("x", 0)) + float(frame.get("width", 0)) / 2.0
        y = float(frame.get("y", 0)) + float(frame.get("height", 0)) / 2.0
    except (TypeError, ValueError):
        return None
    return [round(x, 1), round(y, 1)]


def summarize_ax(snapshot: dict[str, Any] | None, *, max_elements: int = 40) -> dict[str, Any]:
    """Build a compact, log/LLM-friendly summary of an ``ax_snapshot`` result."""
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    elements = snapshot.get("elements") or []
    window_title = None
    key_elements: list[dict[str, Any]] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        role = element.get("role")
        if window_title is None and role == "AXWindow":
            window_title = element.get("title")
        title = element.get("title")
        value = element.get("value")
        description = element.get("description")
        actions = element.get("actions") or []
        focused = element.get("focused")
        if role in _NOISE_ROLES and not (title or value or description or focused):
            continue
        item: dict[str, Any] = {
            "id": element.get("id"),
            "role": role,
        }
        for key in ("subrole", "title", "value", "description"):
            if element.get(key) not in (None, ""):
                item[key] = normalize_ax_text(element.get(key)) if key != "subrole" else element.get(key)
        if element.get("enabled") is not None:
            item["enabled"] = bool(element.get("enabled"))
        if focused:
            item["focused"] = True
        if actions:
            item["actions"] = [str(a) for a in actions]
        center = _center(element.get("frame"))
        if center is not None:
            item["center"] = center
        key_elements.append(item)
        if len(key_elements) >= max_elements:
            break
    return {
        "pid": snapshot.get("pid"),
        "app_name": snapshot.get("app_name"),
        "bundle_id": snapshot.get("bundle_id"),
        "window_title": window_title,
        "truncated": bool(snapshot.get("truncated", False)),
        "element_count": len(elements),
        "elements": key_elements,
    }


@dataclass
class Observation:
    screenshot_path: str | None
    width: int
    height: int
    ax: dict[str, Any]
    summary: dict[str, Any]
    elapsed_ms: float
    screenshot_base64: str | None = None
    ax_error: str | None = None
    video: dict[str, Any] | None = None
    video_strip_path: str | None = None
    screenshot_error: str | None = None

    def to_event_dict(self) -> dict[str, Any]:
        video_brief = None
        if self.video:
            video_brief = {
                "summary": self.video.get("summary"),
                "frames": self.video.get("frames"),
                "changes": self.video.get("changes"),
                "duration_s": self.video.get("duration_s"),
                "strip_path": self.video.get("strip_path"),
            }
        return {
            "screenshot_path": self.screenshot_path,
            "width": self.width,
            "height": self.height,
            "ax_summary": self.summary,
            "ax_error": self.ax_error,
            "screenshot_error": self.screenshot_error,
            "video": video_brief,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class RealObserver:
    """Capture a real screenshot plus an AX snapshot and summarize both."""

    def __init__(
        self,
        screen: ScreenBackend,
        *,
        ax_client: Any = None,
        ax_fn: Callable[[], dict[str, Any]] | None = None,
        screenshot_dir: str | Path | None = None,
        max_nodes: int = 200,
        max_depth: int = 8,
        include_base64: bool = False,
        max_elements: int = 40,
        video: Any = None,
    ) -> None:
        self.screen = screen
        self.ax_client = ax_client
        self.ax_fn = ax_fn
        self.video = video
        self.screenshot_dir = Path(screenshot_dir).expanduser() if screenshot_dir else None
        self.max_nodes = int(max_nodes)
        self.max_depth = int(max_depth)
        self.include_base64 = bool(include_base64)
        self.max_elements = int(max_elements)

    def _snapshot(self) -> tuple[dict[str, Any], str | None]:
        try:
            if self.ax_fn is not None:
                data = self.ax_fn()
            elif self.ax_client is not None:
                data = self.ax_client.request(
                    "ax_snapshot",
                    {"max_nodes": self.max_nodes, "max_depth": self.max_depth},
                )
            else:
                return {}, "no ax client configured"
            return (data if isinstance(data, dict) else {}), None
        except Exception as exc:  # noqa: BLE001 - AX read failure is recorded, not fatal
            return {}, f"{type(exc).__name__}: {exc}"

    def observe(self, *, run_id: str, step: int, phase: str) -> Observation:
        started = time.monotonic()
        path: Path | None = None
        if self.screenshot_dir is not None:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            path = self.screenshot_dir / f"{run_id}-step{step:02d}-{phase}.png"
        kwargs: dict[str, Any] = {"include_base64": self.include_base64}
        if path is not None:
            kwargs["save_path"] = path
        screenshot_error: str | None = None
        try:
            image = self.screen.capture(**kwargs)
        except TypeError:
            # Minimal fake screen backends may only implement capture().
            try:
                image = self.screen.capture()
            except Exception as exc:  # noqa: BLE001 - degrade to AX-only observation
                image = None
                screenshot_error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001 - permission denied / display unavailable
            image = None
            screenshot_error = f"{type(exc).__name__}: {exc}"
        if screenshot_error is not None:
            last: dict[str, Any] = {}
            saved_path = None
            width = 0
            height = 0
            b64 = None
        else:
            last = getattr(self.screen, "last_result", None) or {}
            saved_path = last.get("path") or (str(path) if path is not None else None)
            width = int(getattr(image, "width", 0) or last.get("width") or 0)
            height = int(getattr(image, "height", 0) or last.get("height") or 0)
            b64 = last.get("base64") if self.include_base64 else None
        snapshot, ax_error = self._snapshot()
        summary = summarize_ax(snapshot, max_elements=self.max_elements)
        video_digest: dict[str, Any] | None = None
        video_strip_path: str | None = None
        if self.video is not None:
            try:
                base_dir = self.screenshot_dir
                if base_dir is None:
                    import tempfile

                    base_dir = Path(tempfile.gettempdir()) / "thunder-video"
                base_dir.mkdir(parents=True, exist_ok=True)
                strip_path = base_dir / f"{run_id}-video-strip-{step:02d}-{phase}.png"
                video_digest = self.video.digest(strip_path=strip_path)
                video_strip_path = video_digest.get("strip_path")
            except Exception as exc:  # noqa: BLE001 - video digest is best-effort context
                video_digest = {"summary": f"连续视频不可用：{type(exc).__name__}: {exc}", "frames": 0}
        return Observation(
            screenshot_path=str(saved_path) if saved_path else None,
            width=width,
            height=height,
            ax=snapshot,
            summary=summary,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            screenshot_base64=str(b64) if b64 else None,
            ax_error=ax_error,
            video=video_digest,
            video_strip_path=str(video_strip_path) if video_strip_path else None,
            screenshot_error=screenshot_error,
        )


# ---------------------------------------------------------------------------
# Planners
# ---------------------------------------------------------------------------
class DeepSeekPlannerUnavailable(RuntimeError):
    """Raised when DeepSeekPlanner has no API key and no fallback planner."""


class ScriptedPlanner:
    """Deterministic planner that replays scripted action groups.

    ``actions`` may contain action dicts (one action per step) or lists of
    action dicts (multiple actions executed in one step).
    """

    def __init__(self, actions: list[Any], *, name: str = "scripted") -> None:
        self._groups: list[list[dict[str, Any]]] = []
        for item in actions:
            if isinstance(item, list):
                self._groups.append([dict(a) for a in item])
            elif isinstance(item, dict):
                self._groups.append([dict(item)])
            else:
                raise TypeError(f"unsupported scripted action entry: {type(item)!r}")
        self._index = 0
        self.name = name

    def remaining(self) -> int:
        return max(0, len(self._groups) - self._index)

    async def plan(
        self,
        task: str,
        observation: Observation,
        history: list[dict[str, Any]],
        token: EpochToken,
    ) -> dict[str, Any]:
        token.raise_if_cancelled()
        if self._index >= len(self._groups):
            return {"actions": [], "done": True, "reason": "scripted plan complete"}
        group = self._groups[self._index]
        self._index += 1
        return {
            "actions": group,
            "done": False,
            "reason": f"scripted step {self._index}/{len(self._groups)}",
        }


_DEEPSEEK_SYSTEM_PROMPT = """\
You control a macOS desktop through a JSON action protocol. Reply with ONLY a
JSON object:
{"done": false, "reason": "<short reason>", "actions": [<action>, ...]}
or {"done": true, "reason": "<why the task is complete>", "evidence": "<exact text currently visible on screen that proves completion>", "actions": []}.
Allowed actions:
- {"type": "open_app", "bundle_id": "com.apple.TextEdit"}  (or {"type":"open_app","name":"抖音"})
- {"type": "type", "text": "..."}
- {"type": "key", "key": "return|escape|tab|...", "modifiers": ["cmd"]}
- {"type": "click", "x": 123, "y": 456}
- {"type": "ax_press", "element_id": "e12"}
- {"type": "ax_set_value", "element_id": "e7", "text": "..."}
- {"type": "wait", "ms": 300}
Use the accessibility tree, the continuous-video timeline and the screenshots to
decide the next small batch of actions. When two images are attached, the first
is the contact-sheet video strip (recent seconds, oldest → newest with t= offset
and local intent labels) and the last is the current full screenshot. Use the
strip to understand motion/loading/typing trends; use the last image for exact
coordinates. Never invent element ids; copy them from the AX summary.
When "worker_reports" is present, a team of sub-agents already analysed the
screen in parallel (ax_scout / vision_scout / motion_scout / risk_scout and any
ad-hoc helpers). Treat their reports as advice, not commands: merge them with
your own reading of the screenshot and AX summary, and output the final plan.
If you need extra investigation before acting, you may instead reply
{"spawn": [{"role": "ax_scout|vision_scout|motion_scout|risk_scout|<custom_role>", "goal": "<what to find out>"}], "actions": [], "done": false}
and you will be called again with those sub-agent reports attached.
"""


_DEEPSEEK_SYSTEM_PROMPT_SHORT = """\
你控制 macOS 桌面，只能回复一个 JSON 对象：
{"done": false, "reason": "简短原因", "actions": [<动作>, ...]}
或 {"done": true, "reason": "完成原因", "evidence": "屏幕上能看到的完成证据原文", "actions": []}。
动作：{"type":"open_app","bundle_id":"com.apple.calculator"} / {"type":"open_app","name":"计算器"} /
{"type":"type","text":"..."} / {"type":"key","key":"return|escape|tab|1|2|...","modifiers":[]} /
{"type":"click","x":123,"y":456} / {"type":"ax_press","element_id":"e12"} /
{"type":"ax_set_value","element_id":"e7","text":"..."} / {"type":"wait","ms":300}。
只能使用 AX 摘要里出现过的 element_id；每次给 1-3 个小动作。
如果给了 worker_reports（子智能体报告），把它们当参考意见，综合后输出最终 JSON。
"""


def _validate_plan(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("plan must be a JSON object")
    actions = data.get("actions", [])
    if actions is None:
        actions = []
    if not isinstance(actions, list):
        raise ValueError("'actions' must be a list")
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise ValueError("each action must be an object with a string 'type'")
    done = bool(data.get("done", False))
    reason = str(data.get("reason", ""))
    evidence = str(data.get("evidence", "") or "")
    plan: dict[str, Any] = {
        "actions": actions, "done": done, "reason": reason, "evidence": evidence
    }
    spawn = data.get("spawn")
    if isinstance(spawn, list):
        plan["spawn"] = [s for s in spawn if isinstance(s, dict)]
    return plan


def _trim_ax_summary(summary: Any, max_elements: int) -> Any:
    if not isinstance(summary, dict):
        return summary
    out = dict(summary)
    elements = out.get("elements")
    if isinstance(elements, list):
        out["elements"] = [
            {k: e.get(k) for k in ("element_id", "role", "title", "value", "frame") if isinstance(e, dict) and k in e}
            for e in elements[:max_elements]
        ]
    return out


class DeepSeekPlanner:
    """LLM planner using DeepSeek (screenshot + AX summary -> JSON actions)."""

    name = "deepseek"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: LLMClient | None = None,
        fallback_planner: Any = None,
        max_tokens: int = 1024,
        subagents: bool = False,
        subagent_team: list[str] | tuple[str, ...] | None = None,
        subagent_concurrency: int = 4,
        subagent_deadline_s: float = 30.0,
        subagents_every_step: bool = False,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        fallback_to_ollama: bool = True,
        ollama_model: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        self.fallback_planner = fallback_planner
        self.last_error: str | None = None
        self.on_event = on_event
        self._max_tokens = int(max_tokens)
        self._fallback_to_ollama = bool(fallback_to_ollama)
        self._ollama_model = ollama_model
        self._ollama_base_url = ollama_base_url
        self._provider = "deepseek"
        self.subagents_enabled = bool(subagents)
        self.subagent_team = list(subagent_team) if subagent_team else None
        self.subagent_concurrency = int(subagent_concurrency)
        self.subagent_deadline_s = float(subagent_deadline_s)
        self.subagents_every_step = bool(subagents_every_step)
        self.coordinator: Any = None
        self._subagent_reports: list[dict[str, Any]] = []
        self._subagent_step = 0
        if client is not None:
            self.client = client
            self._provider = getattr(getattr(client, "config", None), "provider", "deepseek")
            self._setup_subagents()
            return
        if api_key is None:
            try:
                from .credentials import load_deepseek_api_key
                key = load_deepseek_api_key()
            except Exception:
                key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        else:
            key = api_key
        if not key:
            message = (
                "DEEPSEEK_API_KEY 未设置，DeepSeekPlanner 无法调用真实模型。"
                "请执行 `export DEEPSEEK_API_KEY=...` 后重试，或回退使用 ScriptedPlanner"
                "（scripts/real_task_demo.py 默认即使用 ScriptedPlanner）。"
            )
            if fallback_planner is None:
                raise DeepSeekPlannerUnavailable(message)
            self.last_error = message
            self.client = None
            return
        config = LLMConfig.preset(
            "deepseek",
            api_key=key,
            model=model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash",
            max_tokens=max_tokens,
        )
        self.client = LLMClient(config)
        self._setup_subagents()

    # ---- sub-agent team ----------------------------------------------------
    def _setup_subagents(self) -> None:
        if not self.subagents_enabled or self.client is None:
            self.coordinator = None
            return
        from .subagents import DEFAULT_TEAM, SubAgentCoordinator

        team = self.subagent_team or list(DEFAULT_TEAM)

        def _emit_report(report: dict[str, Any]) -> None:
            if self.on_event is not None:
                self.on_event("subagent", report)

        ollama = self._provider == "ollama"
        self.coordinator = SubAgentCoordinator(
            self.client,
            team=team,
            max_concurrency=2 if ollama else self.subagent_concurrency,
            deadline_s=75.0 if ollama else self.subagent_deadline_s,
            on_report=_emit_report,
            compact=ollama,
        )

    async def close(self) -> None:
        if self.coordinator is not None:
            await self.coordinator.close()

    _QUOTA_HINTS = (
        "insufficient balance", "insufficient_balance", "402", "401", "unauthorized",
        "invalid api key", "invalid_api_key", "connection refused", "all connection attempts failed",
        "connect error", "name or service not known",
    )

    @classmethod
    def _looks_like_quota_or_network(cls, text: str) -> bool:
        lowered = (text or "").lower()
        return any(h in lowered for h in cls._QUOTA_HINTS)

    def _ollama_target(self) -> tuple[str, str] | None:
        """Return (model, base_url) for a local Ollama fallback, or None."""
        import urllib.request

        base = (
            self._ollama_base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://localhost:11434/v1"
        ).rstrip("/")
        root = base[:-3] if base.endswith("/v1") else base
        try:
            with urllib.request.urlopen(root + "/api/tags", timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
        names = [str(m.get("name") or "") for m in (data.get("models") or []) if isinstance(m, dict)]
        names = [n for n in names if n]
        if not names:
            return None
        wanted = self._ollama_model or os.environ.get("SKYFREE_OLLAMA_MODEL")
        if wanted:
            if wanted in names:
                return wanted, base
            matches = [n for n in names if n.split(":")[0] == wanted.split(":")[0]]
            if matches:
                return matches[0], base
        for preferred in ("qwen3:0.6b", "qwen3:4b", "qwen3:8b", "qwen2.5-coder:1.5b"):
            matches = [n for n in names if n == preferred or n.startswith(preferred.split(":")[0] + ":")]
            if matches:
                return matches[0], base
        return names[0], base

    async def _activate_ollama_fallback(self, reason: str) -> bool:
        if not self._fallback_to_ollama or self._provider == "ollama":
            return False
        if self.client is None or self.client.config.is_fake:
            return False
        target = self._ollama_target()
        if target is None:
            return False
        model, base = target
        self.client = LLMClient(
            LLMConfig.preset(
                "ollama",
                base_url=base,
                model=model,
                timeout_s=75.0,
                max_tokens=min(self._max_tokens, 600),
                max_retries=0,
            )
        )
        self._provider = "ollama"
        self._setup_subagents()
        if self.on_event is not None:
            self.on_event("fallback", {"provider": "ollama", "model": model, "reason": str(reason)[:240]})
        return True

    def _subagent_context(self, observation: Observation) -> dict[str, Any]:
        # P1-3：预测器摘要只读隔离，子智能体只能看到当前画面摘要。
        video_summary = strip_future_prediction_from_summary((observation.video or {}).get("summary"))
        if self._provider == "ollama" and isinstance(video_summary, str) and len(video_summary) > 240:
            video_summary = video_summary[:240]
        return {
            "ax_summary": observation.summary,
            "images": self._images(observation) if self._provider != "ollama" else [],
            "video_summary": video_summary,
        }

    async def _run_subagent_team(
        self, task: str, observation: Observation, history: list[dict[str, Any]], step: int
    ) -> float:
        """Run the parallel scout team; returns cost_usd spent by workers."""
        if self.coordinator is None or not self.coordinator.available():
            return 0.0
        if self.on_event is not None:
            self.on_event("subagents_started", {"step": step, "workers": len(self.coordinator.team)})
        reports = await self.coordinator.run_team(
            task, step=step, history=history, **self._subagent_context(observation)
        )
        errors = " ".join(str(r.get("error") or "") for r in reports if not r.get("ok"))
        if reports and not any(r.get("ok") for r in reports) and self._looks_like_quota_or_network(errors):
            if await self._activate_ollama_fallback(errors):
                self._subagent_reports = []
                if self.on_event is not None:
                    self.on_event("subagents_started", {"step": step, "workers": len(self.coordinator.team)})
                reports = await self.coordinator.run_team(
                    task, step=step, history=history, **self._subagent_context(observation)
                )
        self._subagent_reports = list(reports)
        return sum(float(r.get("cost_usd") or 0.0) for r in reports)

    async def _ask_lead(
        self,
        task: str,
        observation: Observation,
        history: list[dict[str, Any]],
        reports: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        ollama = self._provider == "ollama"
        history_for_prompt = strip_future_prediction_from_context(history[-1:] if ollama else history[-3:])
        payload: dict[str, Any] = {
            "task": task,
            "ax_summary": _trim_ax_summary(observation.summary, 14) if ollama else observation.summary,
            "history": history_for_prompt,
        }
        if observation.screenshot_error:
            payload["screenshot_error"] = (
                "截图不可用（通常是屏幕录制权限未开启或屏幕不可捕获），请仅依据 AX 界面元素继续操作"
                if not ollama else "截图不可用，仅按 AX 元素操作"
            )
        if observation.video:
            video_text = strip_future_prediction_from_summary(observation.video.get("summary"))
            if ollama and isinstance(video_text, str):
                video_text = video_text[:240]
            payload["video_timeline"] = video_text
            if not ollama:
                payload["video_timeline_events"] = observation.video.get("timeline")
        if reports is not None:
            from .subagents import compact_reports

            compacted = compact_reports(reports)
            if ollama:
                for r in compacted:
                    if isinstance(r.get("findings"), str):
                        r["findings"] = r["findings"][:160]
            payload["worker_reports"] = compacted
        prompt = json.dumps(payload, ensure_ascii=False)
        images = self._images(observation) if not ollama else []
        system_prompt = _DEEPSEEK_SYSTEM_PROMPT_SHORT if ollama else _DEEPSEEK_SYSTEM_PROMPT
        if ollama and "qwen3" in str(self.client.config.model).lower():
            system_prompt += "\n/no_think"
        messages = [
            {"role": "system", "content": system_prompt},
            user_message_with_images(prompt, images),
        ]
        try:
            resp = await self.client.complete_json(messages, validator=_validate_plan)
        except LLMError as exc:
            if self._looks_like_quota_or_network(str(exc)) and await self._activate_ollama_fallback(str(exc)):
                try:
                    resp = await self.client.complete_json(messages, validator=_validate_plan)
                except LLMError as exc2:
                    raise RuntimeError(f"DeepSeekPlanner request failed: {exc2}") from exc2
            else:
                raise RuntimeError(f"DeepSeekPlanner request failed: {exc}") from exc
        plan = dict(resp.data)
        plan["reason"] = plan.get("reason") or ""
        plan["usage"] = resp.response.usage.to_dict()
        plan["cost_usd"] = float(resp.response.cost_usd)
        return plan

    def available(self) -> bool:
        return self.client is not None

    def _images(self, observation: Observation) -> list[Any]:
        images: list[Any] = []
        strip = observation.video_strip_path or (observation.video or {}).get("strip_path")
        if strip and Path(str(strip)).is_file():
            images.append(str(strip))
        if observation.screenshot_path and Path(observation.screenshot_path).is_file():
            images.append(observation.screenshot_path)
            return images
        if observation.screenshot_base64:
            try:
                images.append(base64.b64decode(observation.screenshot_base64))
            except Exception:
                pass
        return images

    async def plan(
        self,
        task: str,
        observation: Observation,
        history: list[dict[str, Any]],
        token: EpochToken,
    ) -> dict[str, Any]:
        token.raise_if_cancelled()
        if self.client is None:
            if self.fallback_planner is not None:
                return await _maybe_await(
                    self.fallback_planner.plan(task, observation, history, token)
                )
            raise DeepSeekPlannerUnavailable(self.last_error or "DEEPSEEK_API_KEY 未设置")
        step = len(history) + 1
        extra_cost = 0.0
        reports: list[dict[str, Any]] | None = None
        if self.coordinator is not None:
            if not self._subagent_reports or self.subagents_every_step:
                extra_cost += await self._run_subagent_team(task, observation, history, step)
            reports = list(self._subagent_reports) if self._subagent_reports else None

        plan = await self._ask_lead(task, observation, history, reports)
        extra_cost += float(plan.get("cost_usd", 0.0))

        # The lead may ask for extra ad-hoc sub-agents: run them in parallel
        # and re-ask the lead once with the extra reports attached.
        spawn = plan.get("spawn") if isinstance(plan.get("spawn"), list) else None
        if (
            self.coordinator is not None
            and self.coordinator.available()
            and isinstance(spawn, list)
            and spawn
        ):
            extra_reports = await self.coordinator.spawn(
                spawn, task, step=step, history=history, **self._subagent_context(observation)
            )
            if extra_reports:
                self._subagent_reports.extend(extra_reports)
                extra_cost += sum(float(r.get("cost_usd") or 0.0) for r in extra_reports)
                plan = await self._ask_lead(task, observation, history, list(self._subagent_reports))
                extra_cost += float(plan.get("cost_usd", 0.0))

        plan.pop("spawn", None)
        if reports is not None or self._subagent_reports:
            from .subagents import compact_reports

            plan["worker_reports"] = compact_reports(self._subagent_reports)
        plan["cost_usd"] = round(extra_cost, 8)
        return plan


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------
class AXVerifier:
    """Acceptance verifier that reads AX text/state (not just action results)."""

    def __init__(
        self,
        *,
        app_bundle: str | None = None,
        app_name: str | None = None,
        text_contains: str | list[str] | None = None,
        value_equals: str | list[str] | None = None,
        timeout_s: float = 0.0,
        poll_interval_s: float = 0.25,
        ax_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.app_bundle = app_bundle
        self.app_name = app_name
        if isinstance(text_contains, str):
            text_contains = [text_contains]
        if isinstance(value_equals, str):
            value_equals = [value_equals]
        self.text_contains = [normalize_ax_text(t) for t in (text_contains or [])]
        self.value_equals = [normalize_ax_text(v) for v in (value_equals or [])]
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.ax_provider = ax_provider
        if not (self.app_bundle or self.app_name or self.text_contains or self.value_equals):
            raise ValueError("AXVerifier needs at least one condition")

    def _evaluate(self, snapshot: dict[str, Any]) -> VerifyResult:
        started = time.monotonic()
        if not isinstance(snapshot, dict) or not snapshot:
            return VerifyResult(
                passed=False,
                reason="AX snapshot 为空（无法读取界面状态）",
                raw={"reason": "empty_ax"},
                elapsed_s=time.monotonic() - started,
                model="ax",
            )
        bundle = snapshot.get("bundle_id") or ""
        app_name = normalize_ax_text(snapshot.get("app_name"))
        problems: list[str] = []
        if self.app_bundle and bundle != self.app_bundle:
            problems.append(f"前台 App bundle={bundle!r}，期望 {self.app_bundle!r}")
        if self.app_name and self.app_name.casefold() not in app_name.casefold():
            problems.append(f"前台 App={app_name!r}，期望包含 {self.app_name!r}")
        texts = _element_texts(snapshot)
        joined = "\n".join(texts)
        folded = joined.casefold()
        for needle in self.text_contains:
            if needle.casefold() not in folded:
                problems.append(f"AX 文本未包含 {needle!r}")
        for expected in self.value_equals:
            if not any(t.casefold() == expected.casefold() for t in texts):
                problems.append(f"AX 文本中没有等于 {expected!r} 的值")
        passed = not problems
        reason = "AX 状态符合预期" if passed else "；".join(problems)
        return VerifyResult(
            passed=passed,
            reason=reason,
            raw={
                "app_name": snapshot.get("app_name"),
                "bundle_id": bundle,
                "texts": texts[:30],
                "problems": problems,
            },
            elapsed_s=time.monotonic() - started,
            model="ax",
        )

    def verify(
        self,
        task: str,
        observation: Any,
        result: Any = None,
        *,
        epoch: EpochToken | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> VerifyResult:
        if epoch is not None:
            epoch.raise_if_cancelled()
        snapshot = getattr(observation, "ax", observation)
        if isinstance(snapshot, dict) and isinstance(snapshot.get("ax"), dict):
            snapshot = snapshot["ax"]
        if not isinstance(snapshot, dict):
            snapshot = {}
        deadline = time.monotonic() + max(0.0, self.timeout_s)
        verdict = self._evaluate(snapshot)
        while not verdict.passed and self.ax_provider is not None and time.monotonic() < deadline:
            if epoch is not None:
                epoch.raise_if_cancelled()
            time.sleep(max(0.0, self.poll_interval_s))
            try:
                fresh = self.ax_provider()
            except Exception as exc:  # noqa: BLE001
                verdict = VerifyResult(
                    passed=False,
                    reason=f"AX 轮询失败: {type(exc).__name__}: {exc}",
                    raw={"reason": "ax_provider_error"},
                    model="ax",
                )
                continue
            verdict = self._evaluate(fresh if isinstance(fresh, dict) else {})
        return verdict


# ---------------------------------------------------------------------------
# Event log + outcome
# ---------------------------------------------------------------------------
class RealEventLogger:
    """Append-only JSONL event log for the real loop."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.path = Path(path).expanduser() if path is not None else None
        self.on_event = on_event
        self.events: list[dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def emit(
        self,
        run_id: str,
        epoch: int,
        type: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "event_id": uuid.uuid4().hex[:16],
            "run_id": run_id,
            "epoch": epoch,
            "type": type,
            "timestamp_ms": time.time() * 1000.0,
            "payload": _jsonable(payload or {}),
        }
        self.events.append(event)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        if self.on_event is not None:
            self.on_event(event)
        return event


@dataclass
class RealRunOutcome:
    run_id: str
    task: str
    status: str
    steps: int
    actions_executed: int
    passed: bool
    history: list[dict[str, Any]] = field(default_factory=list)
    verify: VerifyResult | None = None
    budget: dict[str, Any] = field(default_factory=dict)
    event_log_path: str | None = None
    error: str | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "status": self.status,
            "steps": self.steps,
            "actions_executed": self.actions_executed,
            "passed": self.passed,
            "verify": self.verify.to_dict() if self.verify else None,
            "budget": self.budget,
            "event_log_path": self.event_log_path,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------
class RealLoop:
    """Drives observe -> plan -> policy -> act -> observe -> verify."""

    def __init__(
        self,
        *,
        observer: Any,
        planner: Any,
        executor: ActionBackend,
        verifier: Any = None,
        policy: PolicyEngine | None = None,
        budget: Budget | None = None,
        event_log_path: str | Path | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        max_verify_failures: int = 10,
        overlay: Any | None = None,
        verify_each_step: bool = True,
    ) -> None:
        self.observer = observer
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self.policy = policy if policy is not None else PolicyEngine()
        self.ledger = BudgetLedger(budget=budget or Budget(max_steps=12))
        self.events = RealEventLogger(event_log_path, on_event=on_event)
        self.max_verify_failures = int(max_verify_failures)
        self.epochs = EpochManager()
        self._token: EpochToken | None = None
        self.overlay = overlay
        self.verify_each_step = bool(verify_each_step)
        self._last_plan: dict[str, Any] = {}
        self._cursor_pos: tuple[float, float] = (640.0, 400.0)

    # ---- helpers -----------------------------------------------------------
    def _emit(self, token: EpochToken, type: str, payload: dict[str, Any] | None = None) -> None:
        self.events.emit(token.run_id, token.epoch, type, payload)

    @staticmethod
    def _check(token: EpochToken) -> None:
        if not token.is_valid():
            raise EpochCancelled(token.run_id, token.epoch)

    def cancel(self, run_id: str | None = None, epoch: int | None = None) -> bool:
        token = self._token
        if token is None or token.cancelled:
            return False
        if run_id is not None and run_id != token.run_id:
            return False
        if epoch is not None and epoch != token.epoch:
            return False
        return self.epochs.cancel(run_id=run_id, epoch=epoch)

    @staticmethod
    def _resolve_selector(selector: str, observation: Observation) -> str | None:
        """Resolve ``@role=AXTextArea`` style element selectors against the AX summary."""
        spec = selector[1:]
        criteria: dict[str, str] = {}
        for part in spec.split(","):
            if not part:
                continue
            if "=" not in part:
                criteria["role"] = part
                continue
            key, value = part.split("=", 1)
            criteria[key.strip()] = value.strip()
        for element in observation.summary.get("elements") or []:
            if not isinstance(element, dict):
                continue
            if all(str(element.get(key, "")) == value for key, value in criteria.items()):
                element_id = element.get("id")
                if element_id:
                    return str(element_id)
        return None

    def _resolve_action(
        self, action: dict[str, Any], observation: Observation
    ) -> tuple[dict[str, Any] | None, str | None]:
        kind = str(action.get("type", "")).strip().lower()
        if kind not in ("ax_press", "axpress", "ax_set_value", "axsetvalue"):
            return action, None
        element_id = action.get("element_id")
        if not isinstance(element_id, str) or not element_id.startswith("@"):
            return action, None
        resolved = self._resolve_selector(element_id, observation)
        if resolved is None:
            return None, f"element selector {element_id!r} not found in AX summary"
        resolved_action = dict(action)
        resolved_action["element_id"] = resolved
        resolved_action["selector"] = element_id
        return resolved_action, None

    def _policy_check(self, action: dict[str, Any], observation: Observation) -> Decision:
        kind = str(action.get("type", "")).strip().lower()
        policy_type = POLICY_ACTION_MAP.get(kind, kind)
        req = ActionRequest(
            action_type=policy_type,
            params=dict(action),
            app_bundle=observation.summary.get("bundle_id"),
            text=action.get("text") if isinstance(action.get("text"), str) else None,
        )
        return self.policy.evaluate(req)

    @staticmethod
    def _frame_center(element: dict[str, Any]) -> tuple[float, float] | None:
        frame = element.get("frame") if isinstance(element, dict) else None
        if not isinstance(frame, dict):
            return None
        x, y = frame.get("x"), frame.get("y")
        w, h = frame.get("width"), frame.get("height")
        if all(isinstance(v, (int, float)) for v in (x, y, w, h)) and w > 0 and h > 0:
            return (float(x) + float(w) / 2.0, float(y) + float(h) / 2.0)
        return None

    def _cursor_target(
        self, action: dict[str, Any], observation: Observation
    ) -> tuple[float, float] | None:
        kind = str(action.get("type", "")).strip().lower()
        if kind in ("wait", "open_app"):
            return None
        for key_x, key_y in (("x", "y"), ("from_x", "from_y"), ("to_x", "to_y")):
            x, y = action.get(key_x), action.get(key_y)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                return (float(x), float(y))
        elements = observation.summary.get("elements") or []
        if kind in ("ax_press", "ax_press", "axpress", "ax_set_value", "axsetvalue"):
            element_id = action.get("element_id")
            for element in elements:
                if isinstance(element, dict) and element.get("id") == element_id:
                    center = self._frame_center(element)
                    if center is not None:
                        return center
        if kind in ("type", "key", "hotkey"):
            for element in elements:
                if isinstance(element, dict) and element.get("focused"):
                    center = self._frame_center(element)
                    if center is not None:
                        return center
            for element in elements:
                if isinstance(element, dict) and str(element.get("role")) in ("AXWindow", "AXTextArea", "AXTextField"):
                    center = self._frame_center(element)
                    if center is not None:
                        return center
        return None

    def _show_cursor(self, action: dict[str, Any], observation: Observation) -> None:
        if self.overlay is None:
            return
        target = self._cursor_target(action, observation)
        if target is None:
            return
        start = self._cursor_pos
        dx, dy = target[0] - start[0], target[1] - start[1]
        dist = math.hypot(dx, dy)
        duration_ms = int(max(220, min(650, dist * 0.45)))
        # Slight arc so the motion looks natural instead of a ruler-straight jump.
        nx, ny = (-dy, dx) if dist > 1 else (0.0, 0.0)
        arc = min(60.0, dist * 0.12)
        steps = 20
        points: list[tuple[float, float]] = []
        for i in range(1, steps + 1):
            t = i / steps
            ease = t * t * (3 - 2 * t)
            bulge = math.sin(math.pi * ease) * arc / max(dist, 1.0)
            points.append((
                start[0] + dx * ease + nx * bulge,
                start[1] + dy * ease + ny * bulge,
            ))
        try:
            self.overlay.animate_cursor(
                points, id="skyfree", duration_ms=duration_ms, label="SkyFree", color="cyan"
            )
        except Exception:
            pass
        self._cursor_pos = target
        # Virtual cursor only: wait for the animation to arrive. The real system
        # pointer is deliberately NOT moved — the user keeps their own mouse, and
        # the daemon clicks/drags without relocating it.
        time.sleep(duration_ms / 1000.0)

    def _charge_usage(self, usage: dict[str, Any] | None, *, cost_usd: float = 0.0) -> None:
        if not usage and cost_usd == 0.0:
            return
        usage = usage or {}
        tokens = usage.get("tokens")
        if tokens is None:
            tokens = usage.get("total_tokens")
        if tokens is None:
            tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        cost = float(usage.get("cost_usd", cost_usd))
        if tokens or cost:
            self.ledger.charge(tokens=int(tokens), cost_usd=cost)

    def _observe(self, token: EpochToken, step: int, phase: str) -> Observation:
        if hasattr(self.observer, "observe"):
            try:
                obs = self.observer.observe(run_id=token.run_id, step=step, phase=phase)
            except TypeError:
                obs = self.observer.observe()
        else:
            obs = self.observer()
        if not isinstance(obs, Observation):
            raise TypeError(f"observer returned unsupported type: {type(obs)!r}")
        return obs

    def _outcome(
        self,
        token: EpochToken,
        task: str,
        status: str,
        *,
        started: float,
        history: list[dict[str, Any]],
        verify: VerifyResult | None = None,
        error: str | None = None,
    ) -> RealRunOutcome:
        outcome = RealRunOutcome(
            run_id=token.run_id,
            task=task,
            status=status,
            steps=self.ledger.steps,
            actions_executed=getattr(self, "_actions_executed", 0),
            passed=(verify.passed if verify is not None else status == "done"),
            history=history,
            verify=verify,
            budget=self.ledger.snapshot(),
            event_log_path=str(self.events.path) if self.events.path else None,
            error=error,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )
        self._emit(
            token,
            "run_done",
            {
                "status": status,
                "steps": outcome.steps,
                "actions_executed": outcome.actions_executed,
                "passed": outcome.passed,
                "reason": verify.reason if verify else None,
                "error": error,
                "budget": outcome.budget,
                "elapsed_ms": round(outcome.elapsed_ms, 2),
            },
        )
        return outcome

    def _budget_exceeded(
        self,
        token: EpochToken,
        task: str,
        exc: BudgetExceeded,
        *,
        started: float,
        history: list[dict[str, Any]],
        verify: VerifyResult | None,
    ) -> RealRunOutcome:
        self._emit(
            token,
            "budget_exceeded",
            {
                "kind": exc.kind,
                "limit": exc.limit,
                "used": exc.used,
                "budget": self.ledger.snapshot(),
            },
        )
        return self._outcome(
            token,
            task,
            "budget_exceeded",
            started=started,
            history=history,
            verify=verify,
            error=str(exc),
        )

    # ---- main loop ---------------------------------------------------------
    async def run(self, task: str, *, run_id: str | None = None) -> RealRunOutcome:
        started = time.monotonic()
        token = self.epochs.start_run(run_id)
        self._token = token
        self._actions_executed = 0
        history: list[dict[str, Any]] = []
        last_verify: VerifyResult | None = None
        failures = 0
        self._emit(
            token,
            "run_started",
            {
                "task": task,
                "planner": type(self.planner).__name__,
                "budget": self.ledger.snapshot(),
            },
        )
        try:
            while True:
                self._check(token)
                try:
                    self.ledger.charge(steps=1)
                except BudgetExceeded as exc:
                    return self._budget_exceeded(
                        token, task, exc, started=started, history=history, verify=last_verify
                    )
                self._emit(token, "budget_updated", self.ledger.snapshot())

                # ---- observe (pre) -----------------------------------------
                obs_started = time.monotonic()
                observation = self._observe(token, self.ledger.steps, "pre")
                self._check(token)
                self._emit(
                    token,
                    "observe",
                    {
                        "phase": "pre",
                        "step": self.ledger.steps,
                        **observation.to_event_dict(),
                        "observe_elapsed_ms": round((time.monotonic() - obs_started) * 1000.0, 2),
                    },
                )

                # ---- plan --------------------------------------------------
                plan_started = time.monotonic()
                plan = self.planner.plan(task, observation, history, token)
                if inspect.isawaitable(plan):
                    plan = await plan
                self._check(token)
                if plan is None:
                    plan = {"actions": [], "done": True}
                elif isinstance(plan, list):
                    plan = {"actions": plan}
                if not isinstance(plan, dict):
                    raise TypeError(f"planner returned unsupported type: {type(plan)!r}")
                actions = list(plan.get("actions") or [])
                done = bool(plan.get("done"))
                self._last_plan = dict(plan)
                self._emit(
                    token,
                    "plan",
                    {
                        "actions": actions,
                        "done": done,
                        "reason": plan.get("reason"),
                        "planner": type(self.planner).__name__,
                        "elapsed_ms": round((time.monotonic() - plan_started) * 1000.0, 2),
                        **(
                            {"worker_reports": plan.get("worker_reports")}
                            if plan.get("worker_reports")
                            else {}
                        ),
                    },
                )
                try:
                    self._charge_usage(plan.get("usage"), cost_usd=float(plan.get("cost_usd", 0.0)))
                except BudgetExceeded as exc:
                    return self._budget_exceeded(
                        token, task, exc, started=started, history=history, verify=last_verify
                    )

                if done or not actions:
                    if self.verifier is not None and last_verify is None:
                        verify_started = time.monotonic()
                        verdict = await self._run_verifier(
                            task,
                            observation,
                            {
                                "actions": [],
                                "results": [],
                                "plan": plan,
                                "actions_executed": getattr(self, "_actions_executed", 0),
                            },
                            token,
                            history,
                        )
                        self._check(token)
                        last_verify = verdict
                        self._emit(
                            token,
                            "verify",
                            {
                                **verdict.to_dict(),
                                "step": self.ledger.steps,
                                "elapsed_ms": round((time.monotonic() - verify_started) * 1000.0, 2),
                            },
                        )
                    status = "done" if (last_verify is None or last_verify.passed) else "failed"
                    return self._outcome(
                        token, task, status, started=started, history=history, verify=last_verify
                    )

                # ---- resolve element selectors + policy preflight ------------
                resolved_actions: list[dict[str, Any]] = []
                for action in actions:
                    resolved_action, resolve_error = self._resolve_action(action, observation)
                    if resolved_action is None:
                        failed = {
                            "ok": False,
                            "backend": "real_loop",
                            "action": action,
                            "error_code": "element_not_found",
                            "message": resolve_error,
                        }
                        self._emit(
                            token,
                            "action",
                            {
                                "step": self.ledger.steps,
                                "action": action,
                                "result": failed,
                                "elapsed_ms": 0.0,
                            },
                        )
                        return self._outcome(
                            token,
                            task,
                            "action_failed",
                            started=started,
                            history=history,
                            verify=last_verify,
                            error=resolve_error,
                        )
                    resolved_actions.append(resolved_action)
                for action in resolved_actions:
                    decision = self._policy_check(action, observation)
                    if decision.level is not RiskLevel.AUTO:
                        rejected = {
                            "ok": False,
                            "backend": "policy",
                            "action": action,
                            "error_code": "policy_denied",
                            "message": decision.reason,
                            "decision": decision.to_dict(),
                        }
                        self._emit(
                            token,
                            "action",
                            {
                                "step": self.ledger.steps,
                                "action": action,
                                "result": rejected,
                                "elapsed_ms": 0.0,
                            },
                        )
                        return self._outcome(
                            token,
                            task,
                            "policy_denied",
                            started=started,
                            history=history,
                            verify=last_verify,
                            error=f"policy {decision.level.value} ({decision.rule_id}): {decision.reason}",
                        )

                # ---- execute ----------------------------------------------
                action_results: list[dict[str, Any]] = []
                for action in resolved_actions:
                    self._check(token)
                    self._show_cursor(action, observation)
                    act_started = time.monotonic()
                    result = self.executor.execute(action, epoch=token.epoch)
                    if inspect.isawaitable(result):
                        result = await result
                    elapsed = (time.monotonic() - act_started) * 1000.0
                    self._actions_executed += 1
                    action_results.append(result)
                    self._emit(
                        token,
                        "action",
                        {
                            "step": self.ledger.steps,
                            "action": action,
                            "result": result,
                            "elapsed_ms": round(elapsed, 2),
                        },
                    )
                    self._check(token)
                    if isinstance(result, dict) and not result.get("ok", False):
                        code = result.get("error_code") or (result.get("error") or {}).get("code")
                        status = "cancelled" if code == "cancelled" else "action_failed"
                        return self._outcome(
                            token,
                            task,
                            status,
                            started=started,
                            history=history,
                            verify=last_verify,
                            error=str(result.get("message") or result.get("error") or code),
                        )

                # ---- observe (post) ---------------------------------------
                post_obs = self._observe(token, self.ledger.steps, "post")
                self._check(token)
                self._emit(
                    token,
                    "observe",
                    {
                        "phase": "post",
                        "step": self.ledger.steps,
                        **post_obs.to_event_dict(),
                    },
                )

                # ---- verify ------------------------------------------------
                verdict: VerifyResult | None = None
                if self.verifier is not None and self.verify_each_step:
                    verify_started = time.monotonic()
                    verdict = await self._run_verifier(
                        task,
                        post_obs,
                        {"actions": actions, "results": action_results},
                        token,
                        history,
                    )
                    self._check(token)
                    last_verify = verdict
                    self._emit(
                        token,
                        "verify",
                        {
                            **verdict.to_dict(),
                            "step": self.ledger.steps,
                            "elapsed_ms": round((time.monotonic() - verify_started) * 1000.0, 2),
                        },
                    )
                    if verdict.passed:
                        return self._outcome(
                            token,
                            task,
                            "done",
                            started=started,
                            history=history,
                            verify=last_verify,
                        )
                    failures += 1

                history.append(
                    {
                        "step": self.ledger.steps,
                        "observation": observation.to_event_dict(),
                        "post_observation": post_obs.to_event_dict(),
                        "actions": _jsonable(actions),
                        "results": _jsonable(action_results),
                        "verify": verdict.to_dict() if verdict else None,
                    }
                )
                if failures >= self.max_verify_failures:
                    return self._outcome(
                        token,
                        task,
                        "failed",
                        started=started,
                        history=history,
                        verify=last_verify,
                        error="too many verify failures",
                    )
        except (EpochCancelled, asyncio.CancelledError):
            self._emit(
                token,
                "run_cancelled",
                {"run_id": token.run_id, "epoch": token.epoch, "steps": self.ledger.steps},
            )
            return self._outcome(
                token,
                task,
                "cancelled",
                started=started,
                history=history,
                verify=last_verify,
                error="cancelled",
            )
        except Exception as exc:  # noqa: BLE001
            self._emit(token, "error", {"error": f"{type(exc).__name__}: {exc}"})
            return self._outcome(
                token,
                task,
                "error",
                started=started,
                history=history,
                verify=last_verify,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def _run_verifier(
        self,
        task: str,
        observation: Observation,
        result: Any,
        token: EpochToken,
        history: list[dict[str, Any]],
    ) -> VerifyResult:
        verifier = self.verifier
        if isinstance(result, dict):
            result = dict(result)
            result.setdefault("actions_executed", getattr(self, "_actions_executed", 0))
            result.setdefault("plan", getattr(self, "_last_plan", {}))
        if hasattr(verifier, "verify"):
            try:
                res = verifier.verify(
                    task, observation, result, epoch=token, history=history
                )
            except TypeError:
                res = verifier.verify(task, observation, result)
        else:
            res = verifier(task, observation, result)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, dict):
            res = VerifyResult(
                passed=bool(res.get("pass", res.get("passed", False))),
                reason=str(res.get("reason", "")),
                raw=res,
            )
        if not isinstance(res, VerifyResult):
            raise TypeError(f"verifier returned unsupported type: {type(res)!r}")
        return res


# ---------------------------------------------------------------------------
# Built-in demo scripts
# ---------------------------------------------------------------------------
def calc_script() -> list[list[dict[str, Any]]]:
    """Open Calculator, compute 12*34 and wait for the result."""
    return [
        [
            {"type": "open_app", "bundle_id": "com.apple.calculator"},
            {"type": "wait", "ms": 900},
            {"type": "key", "key": "escape"},
        ],
        [
            {"type": "type", "text": "12*34"},
            {"type": "key", "key": "return"},
            {"type": "wait", "ms": 300},
        ],
    ]


def textedit_script(text: str = "SkyFree 真实闭环验证") -> list[list[dict[str, Any]]]:
    """Open TextEdit, create a new document and type the given text."""
    return [
        [
            {"type": "open_app", "bundle_id": "com.apple.TextEdit"},
            {"type": "wait", "ms": 1200},
            {"type": "key", "key": "n", "modifiers": ["cmd"]},
            {"type": "wait", "ms": 800},
        ],
        [
            {"type": "ax_set_value", "element_id": "@role=AXTextArea", "text": text},
            {"type": "wait", "ms": 300},
        ],
    ]


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return repr(value)
