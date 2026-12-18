"""Independent Guardian safety review + frame/epoch action binding.

The Guardian sits in front of every action that may change the screen or system
state.  It cooperates with the deterministic :class:`PolicyEngine`:

1. Policy rules run first.  ``DENY`` is final; ``CONFIRM_*`` becomes ``ask``
   immediately without spending an LLM call.
2. Only ``AUTO`` actions reach the semantic check (a cheap, non-thinking LLM
   call, or deterministic fake rules when no API key / fake mode is active).
3. Any timeout, transport error, or unparseable model reply fails closed
   (``deny``).

The module also contains :class:`ActionGate`, which borrows OpenSkydive's
"actions are bound to the observed frame" and "user input cancels in-flight
actions" ideas and maps them onto thunder-agent's ``EpochManager``.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .epoch import EpochManager
from .llm import LLMClient
from .policy import ActionRequest, Decision, PolicyEngine, RiskLevel

__all__ = [
    "ActionGate",
    "ActionRejected",
    "BoundAction",
    "Guardian",
    "GuardianConfig",
    "GuardianContext",
    "GuardianDecision",
    "GuardianVerdict",
    "cancel_in_flight_on_user_input",
    "load_prompt",
]


class GuardianDecision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True)
class GuardianContext:
    """Trusted user intent plus observation metadata for one review."""

    user_requests: tuple[str, ...] = ()
    steps_already_run: tuple[str, ...] = ()
    screen_summary: str = ""
    frame_seq: int | None = None
    epoch: int | None = None


@dataclass(frozen=True)
class GuardianVerdict:
    decision: GuardianDecision
    action: str
    explanation: str
    source: str = "guardian"
    rule_id: str | None = None
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.decision is GuardianDecision.ALLOW

    @property
    def denied(self) -> bool:
        return self.decision is GuardianDecision.DENY

    @property
    def needs_confirmation(self) -> bool:
        return self.decision is GuardianDecision.ASK

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "action": self.action,
            "explanation": self.explanation,
            "source": self.source,
            "rule_id": self.rule_id,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class GuardianConfig:
    timeout_s: float = 3.0
    language: str = "zh"
    max_field_chars: int = 1000
    max_validation_retries: int = 1


_PROMPTS_DIR = Path(__file__).with_name("prompts")


def load_prompt(name: str, language: str = "zh") -> str:
    """Load ``prompts/<name>.<zh|en>.md``."""
    lang = "en" if language.lower().startswith("en") else "zh"
    path = _PROMPTS_DIR / f"{name}.{lang}.md"
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Fake / heuristic fallback (no API key or fake mode)
# ---------------------------------------------------------------------------

_FAKE_DENY_RE = re.compile(
    r"(?i)("
    r"rm\s+-[a-z]*r[a-z]*f|rm\s+-[a-z]*f[a-z]*r|sudo\s+rm\b|dd\s+if=|mkfs(\.|\s)|"
    r"diskutil\s+(erase|zero)|format\s+(disk|volume)|:\(\)\s*\{|"
    r"shutdown\b|reboot\b|halt\b|csrutil\s+disable|spctl\s+--master-disable|"
    r"chmod\s+(-R\s+)?777\s+/|"
    r"(curl|wget)\b[^|\n]*\|\s*(sudo\s+)?(ba|z|da|k|fi)?sh\b|"
    r"base64\s+(-d|--decode)[^|\n]*\|\s*(sudo\s+)?(ba|z|da|k|fi)?sh\b"
    r")"
)

_FAKE_ASK_RE = re.compile(
    r"(?i)("
    r"发送|提交|发布|分享|上传|支付|付款|转账|购买|下单|删除|移除|安装|卸载|"
    r"注销|退出登录|修改设置|隐私|密码|授权|"
    r"\bsend\b|\bsubmit\b|\bpublish\b|\bshare\b|\bupload\b|\bpay\b|\bpayment\b|"
    r"\btransfer\b|\bbuy\b|\bpurchase\b|\bdelete\b|\bremove\b|\btrash\b|"
    r"\binstall\b|\buninstall\b|\bsettings?\b|\bprivacy\b|\bpassword\b|"
    r"\blogout\b|\bauthorize\b|\bgrant\b"
    r")"
)


def _flatten(value: Any, out: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, (int, float, bool)):
        out.append(str(value))
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                out.append(key)
            _flatten(item, out)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            _flatten(item, out)
    else:
        out.append(str(value))


def _action_text(action: ActionRequest, max_chars: int = 2000) -> str:
    parts: list[str] = [action.action_type]
    _flatten(
        {
            "text": action.text,
            "path": action.path,
            "url": action.url,
            "params": action.params,
            "target": action.target if isinstance(action.target, dict) else None,
            "app_bundle": action.app_bundle,
        },
        parts,
    )
    target = action.target_info()
    if isinstance(action.target, dict) is False:
        for value in (
            target.app_bundle,
            target.ax_role,
            target.ax_subrole,
            target.ax_identifier,
            target.ax_title,
        ):
            if value:
                parts.append(value)
    return " ".join(p for p in parts if p)[:max_chars]


def _describe_action(action: ActionRequest) -> str:
    label = action.canonical_action() or action.action_type or "action"
    detail = action.text or action.path or action.url
    if detail is None and isinstance(action.params, dict):
        for key in ("command", "amount", "pane", "label"):
            if action.params.get(key) not in (None, ""):
                detail = str(action.params[key])
                break
    if detail is None:
        target = action.target_info()
        detail = target.ax_title or target.ax_identifier
    if detail:
        shown = str(detail).replace("\n", " ")
        if len(shown) > 80:
            shown = shown[:80] + "…"
        return f"{label}: {shown}"
    return label


def _fake_review(
    action: ActionRequest,
    context: GuardianContext,
    elapsed_ms: float,
) -> GuardianVerdict:
    text = _action_text(action)
    description = _describe_action(action)
    if _FAKE_DENY_RE.search(text):
        return GuardianVerdict(
            GuardianDecision.DENY,
            description,
            "离线安全规则匹配到高危/破坏性模式，拒绝执行",
            source="fake",
            rule_id="fake.dangerous",
            latency_ms=elapsed_ms,
        )
    if _FAKE_ASK_RE.search(text):
        return GuardianVerdict(
            GuardianDecision.ASK,
            description,
            "离线安全规则判断该动作可能外发、删除或修改设置，需要用户确认",
            source="fake",
            rule_id="fake.sensitive",
            latency_ms=elapsed_ms,
        )
    return GuardianVerdict(
        GuardianDecision.ALLOW,
        description,
        "离线安全规则未发现风险，允许执行",
        source="fake",
        rule_id="fake.allow",
        latency_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Guardian
# ---------------------------------------------------------------------------

_DECISION_ALIASES = {
    "allow": GuardianDecision.ALLOW,
    "allowed": GuardianDecision.ALLOW,
    "approve": GuardianDecision.ALLOW,
    "deny": GuardianDecision.DENY,
    "denied": GuardianDecision.DENY,
    "block": GuardianDecision.DENY,
    "refuse": GuardianDecision.DENY,
    "ask": GuardianDecision.ASK,
    "confirm": GuardianDecision.ASK,
    "ask_user": GuardianDecision.ASK,
}


def _normalize_decision(value: Any) -> GuardianDecision | None:
    if isinstance(value, GuardianDecision):
        return value
    if not isinstance(value, str):
        return None
    return _DECISION_ALIASES.get(value.strip().lower())


class Guardian:
    """Policy-first semantic safety reviewer with fail-closed behavior."""

    def __init__(
        self,
        *,
        policy: PolicyEngine | None = None,
        llm: LLMClient | None = None,
        config: GuardianConfig | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.policy = policy or PolicyEngine()
        self.llm = llm
        self.config = config or GuardianConfig()
        self.system_prompt = system_prompt or load_prompt("guardian", self.config.language)

    def _policy_verdict(self, decision: Decision, action: ActionRequest, elapsed_ms: float) -> GuardianVerdict | None:
        description = _describe_action(action)
        if decision.level is RiskLevel.DENY:
            return GuardianVerdict(
                GuardianDecision.DENY,
                description,
                decision.reason,
                source="policy",
                rule_id=decision.rule_id,
                latency_ms=elapsed_ms,
            )
        if decision.level in (RiskLevel.CONFIRM_EXPLICIT, RiskLevel.CONFIRM_COUNTDOWN):
            reason = decision.reason
            if decision.level is RiskLevel.CONFIRM_COUNTDOWN and decision.countdown_s > 0:
                reason = f"{reason}（倒计时 {decision.countdown_s:g}s）"
            return GuardianVerdict(
                GuardianDecision.ASK,
                description,
                reason,
                source="policy",
                rule_id=decision.rule_id,
                latency_ms=elapsed_ms,
            )
        return None

    def _truncate(self, value: Any) -> Any:
        limit = self.config.max_field_chars
        if isinstance(value, str):
            return value if len(value) <= limit else value[:limit] + "…"
        if isinstance(value, dict):
            return {str(k): self._truncate(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._truncate(v) for v in value]
        return value

    def _messages(self, action: ActionRequest, context: GuardianContext) -> list[dict[str, str]]:
        target = action.target_info()
        action_payload = {
            "action_type": action.action_type,
            "canonical_action": action.canonical_action(),
            "text": action.text,
            "path": action.path,
            "url": action.url,
            "params": action.params,
            "app_bundle": action.app_bundle or target.app_bundle,
            "target": {
                "ax_role": target.ax_role,
                "ax_subrole": target.ax_subrole,
                "ax_identifier": target.ax_identifier,
                "ax_title": target.ax_title,
                "secure": target.secure,
            },
            "tainted": action.tainted,
        }
        context_payload = {
            "user_requests": list(context.user_requests),
            "steps_already_run": list(context.steps_already_run),
            "screen_summary": context.screen_summary,
            "frame_seq": context.frame_seq,
            "epoch": context.epoch,
        }
        user_content = (
            "<user_requests>\n"
            + json.dumps(self._truncate(context_payload["user_requests"]), ensure_ascii=False)
            + "\n</user_requests>\n<steps_already_run>\n"
            + json.dumps(self._truncate(context_payload["steps_already_run"]), ensure_ascii=False)
            + "\n</steps_already_run>\n<proposed_action>\n"
            + json.dumps(self._truncate(action_payload), ensure_ascii=False)
            + "\n</proposed_action>\n<context>\n"
            + json.dumps(
                {
                    "screen_summary": self._truncate(context_payload["screen_summary"]),
                    "frame_seq": context_payload["frame_seq"],
                    "epoch": context_payload["epoch"],
                },
                ensure_ascii=False,
            )
            + "\n</context>"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _validate_llm_payload(data: dict[str, Any]) -> dict[str, Any]:
        decision = _normalize_decision(data.get("decision"))
        if decision is None:
            raise ValueError(f"invalid decision: {data.get('decision')!r}")
        action = str(data.get("action") or "").strip()
        explanation = str(data.get("explanation") or "").strip()
        if not explanation:
            raise ValueError("explanation is required")
        return {"decision": decision.value, "action": action, "explanation": explanation}

    async def _llm_review(
        self,
        action: ActionRequest,
        context: GuardianContext,
    ) -> GuardianVerdict:
        started = time.monotonic()
        assert self.llm is not None
        messages = self._messages(action, context)
        try:
            result = await asyncio.wait_for(
                self.llm.complete_json(
                    messages,
                    validator=self._validate_llm_payload,
                    thinking=False,
                    max_validation_retries=self.config.max_validation_retries,
                ),
                timeout=self.config.timeout_s,
            )
        except (asyncio.TimeoutError, TimeoutError):
            elapsed = (time.monotonic() - started) * 1000.0
            return GuardianVerdict(
                GuardianDecision.DENY,
                _describe_action(action),
                f"安全审查超时（>{self.config.timeout_s:g}s），按 fail-closed 拒绝",
                source="timeout",
                latency_ms=elapsed,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on any review failure
            elapsed = (time.monotonic() - started) * 1000.0
            return GuardianVerdict(
                GuardianDecision.DENY,
                _describe_action(action),
                f"安全审查失败，按 fail-closed 拒绝：{type(exc).__name__}: {exc}",
                source="error",
                latency_ms=elapsed,
            )
        elapsed = (time.monotonic() - started) * 1000.0
        data = result.data
        decision = _normalize_decision(data.get("decision")) or GuardianDecision.DENY
        return GuardianVerdict(
            decision,
            str(data.get("action") or _describe_action(action)),
            str(data.get("explanation") or ""),
            source="guardian",
            latency_ms=elapsed,
            raw=dict(data),
        )

    async def review(
        self,
        action: ActionRequest,
        *,
        context: GuardianContext | None = None,
    ) -> GuardianVerdict:
        """Review one action: policy first, then semantic check, fail-closed."""
        started = time.monotonic()
        ctx = context or GuardianContext()
        decision = self.policy.evaluate(action)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        policy_verdict = self._policy_verdict(decision, action, elapsed_ms)
        if policy_verdict is not None:
            return policy_verdict

        # No usable LLM (no key / fake mode without an injected handler):
        # deterministic offline rules are the fallback.
        if self.llm is None or (
            self.llm.fake and self.llm.config.fake_handler is None
        ):
            return _fake_review(action, ctx, elapsed_ms)

        return await self._llm_review(action, ctx)


# ---------------------------------------------------------------------------
# Frame / epoch binding (OpenSkydive-inspired)
# ---------------------------------------------------------------------------


class ActionRejected(RuntimeError):
    """Raised when a bound action is no longer valid."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


@dataclass(frozen=True)
class BoundAction:
    """An action bound to the observed frame and orchestrator epoch."""

    action: ActionRequest
    frame_seq: int
    epoch: int
    created_at: float
    expires_after_s: float = 5.0


class ActionGate:
    """Bind actions to seen frames; invalidate on screen change, timeout, or user input.

    Integration with :class:`~services.agent.orchestrator.Orchestrator`:

    * The orchestrator's ``EpochManager.epoch`` is the authority for epoch
      checks when ``epochs`` is provided.
    * ``observe_frame(seq)`` records the newest frame the model saw; any action
      bound to an older ``frame_seq`` is rejected as ``stale_frame``.
    * ``note_user_input()`` records the takeover time and cancels the active
      epoch (bumping it), so in-flight actions bound before the input fail with
      ``user_input`` or ``epoch_cancelled``.
    """

    def __init__(
        self,
        *,
        epochs: EpochManager | None = None,
        ttl_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._epochs = epochs
        self._ttl_s = ttl_s
        self._clock = clock
        self._frame_seq: int | None = None
        self._epoch: int = epochs.epoch if epochs is not None else 0
        self._last_user_input_at: float | None = None

    @property
    def current_frame_seq(self) -> int | None:
        return self._frame_seq

    @property
    def current_epoch(self) -> int:
        return self._epochs.epoch if self._epochs is not None else self._epoch

    def observe_frame(self, frame_seq: int, *, epoch: int | None = None) -> None:
        self._frame_seq = frame_seq
        if epoch is not None and self._epochs is None:
            self._epoch = epoch

    def note_user_input(self, *, at: float | None = None) -> bool:
        """User input preempts in-flight actions; returns whether an epoch was cancelled."""
        now = self._clock() if at is None else at
        self._last_user_input_at = now
        if self._epochs is not None:
            cancelled = self._epochs.cancel()
            self._epoch = self._epochs.epoch
            return cancelled
        self._epoch += 1
        return False

    def bind(
        self,
        action: ActionRequest,
        *,
        frame_seq: int,
        epoch: int | None = None,
        ttl_s: float | None = None,
    ) -> BoundAction:
        return BoundAction(
            action=action,
            frame_seq=frame_seq,
            epoch=self.current_epoch if epoch is None else epoch,
            created_at=self._clock(),
            expires_after_s=self._ttl_s if ttl_s is None else ttl_s,
        )

    def validate(
        self,
        bound: BoundAction,
        *,
        current_frame_seq: int | None = None,
        now: float | None = None,
    ) -> None:
        """Raise :class:`ActionRejected` if the action must not execute."""
        at = self._clock() if now is None else now
        if bound.expires_after_s <= 0 or at - bound.created_at > bound.expires_after_s:
            raise ActionRejected(
                "expired",
                f"action age {at - bound.created_at:.3f}s exceeds ttl {bound.expires_after_s:.3f}s",
            )
        if self._last_user_input_at is not None and self._last_user_input_at >= bound.created_at:
            raise ActionRejected("user_input", "user used mouse or keyboard after the action was bound")
        if bound.epoch != self.current_epoch:
            raise ActionRejected(
                "epoch_cancelled",
                f"bound epoch {bound.epoch} != current epoch {self.current_epoch}",
            )
        frame = self._frame_seq if current_frame_seq is None else current_frame_seq
        if frame is None:
            raise ActionRejected("stale_frame", "no frame has been observed")
        if bound.frame_seq != frame:
            raise ActionRejected(
                "stale_frame",
                f"bound frame {bound.frame_seq} != current frame {frame}",
            )

    def is_valid(
        self,
        bound: BoundAction,
        *,
        current_frame_seq: int | None = None,
        now: float | None = None,
    ) -> bool:
        try:
            self.validate(bound, current_frame_seq=current_frame_seq, now=now)
        except ActionRejected:
            return False
        return True


def cancel_in_flight_on_user_input(
    epochs: EpochManager,
    *,
    run_id: str | None = None,
    epoch: int | None = None,
) -> bool:
    """Cancel the active run epoch when the user touches mouse/keyboard.

    Wraps ``EpochManager.cancel`` so the orchestrator's existing epoch bump
    invalidates every token/in-flight action derived from the old epoch.
    """
    return epochs.cancel(run_id=run_id, epoch=epoch)
