"""DeepSeek thinking-mode verifier with shadow verification and epoch cancellation."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, ConfigDict, Field

from .epoch import EpochCancelled, EpochToken
from .llm import JSONValidationError, LLMClient, LLMResponse

VERIFIER_SYSTEM_PROMPT = (
    "You are the acceptance verifier for a desktop agent. You receive the task, "
    "the latest observation and the executed action result. Think carefully, then "
    "decide whether the task is complete. Reply with ONLY a JSON object: "
    '{"pass": true|false, "reason": "<short reason>", '
    '"next_action": <string|null|object>}.'
)


class VerifyOutput(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    passed: bool = Field(alias="pass")
    reason: str = ""
    next_action: Any = None


class VerificationError(RuntimeError):
    pass


@dataclass
class VerifyResult:
    passed: bool
    reason: str
    next_action: Any = None
    raw: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    skipped: bool = False
    cancelled: bool = False
    elapsed_s: float = 0.0
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass": self.passed,
            "reason": self.reason,
            "next_action": self.next_action,
            "attempts": self.attempts,
            "skipped": self.skipped,
            "cancelled": self.cancelled,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "model": self.model,
        }


def validate_verify_output(data: dict[str, Any]) -> dict[str, Any]:
    obj = VerifyOutput.model_validate(data)
    return obj.model_dump(by_alias=True)


class Verifier:
    """Thinking-mode acceptance verifier; also supports fire-and-forget shadow runs."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        thinking: bool = True,
        max_validation_retries: int = 2,
        system_prompt: str = VERIFIER_SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.thinking = thinking
        self.max_validation_retries = max_validation_retries
        self.system_prompt = system_prompt
        self._shadow_tasks: set[asyncio.Task[VerifyResult]] = set()

    def build_messages(
        self,
        task: str,
        observation: Any = None,
        action_result: Any = None,
        history: list[Any] | None = None,
    ) -> list[dict]:
        payload = {
            "task": task,
            "observation": _jsonable(observation),
            "action_result": _jsonable(action_result),
            "history": _jsonable(history or []),
        }
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    async def verify(
        self,
        task: str,
        observation: Any = None,
        action_result: Any = None,
        *,
        epoch: EpochToken | None = None,
        history: list[Any] | None = None,
    ) -> VerifyResult:
        if epoch is not None and not epoch.is_valid():
            raise EpochCancelled(epoch.run_id, epoch.epoch)
        start = time.monotonic()
        messages = self.build_messages(task, observation, action_result, history)
        try:
            jr = await self.llm.complete_json(
                messages,
                validator=validate_verify_output,
                thinking=self.thinking,
                max_validation_retries=self.max_validation_retries,
            )
        except JSONValidationError as exc:
            raise VerificationError(str(exc)) from exc
        if epoch is not None and not epoch.is_valid():
            raise EpochCancelled(epoch.run_id, epoch.epoch)
        data = jr.data
        resp: LLMResponse = jr.response
        return VerifyResult(
            passed=bool(data.get("pass", False)),
            reason=str(data.get("reason", "")),
            next_action=data.get("next_action"),
            raw=data,
            attempts=jr.attempts,
            usage=resp.usage.to_dict(),
            cost_usd=resp.cost_usd,
            elapsed_s=time.monotonic() - start,
            model=resp.model,
        )

    async def verify_safe(
        self,
        task: str,
        observation: Any = None,
        action_result: Any = None,
        *,
        epoch: EpochToken | None = None,
        history: list[Any] | None = None,
    ) -> VerifyResult:
        """Like verify() but converts epoch cancellation into a skipped result."""
        try:
            return await self.verify(
                task, observation, action_result, epoch=epoch, history=history
            )
        except EpochCancelled:
            return VerifyResult(
                passed=False,
                reason="cancelled",
                skipped=True,
                cancelled=True,
            )

    def shadow_verify(
        self,
        task: str,
        observation: Any = None,
        action_result: Any = None,
        *,
        epoch: EpochToken | None = None,
        history: list[Any] | None = None,
        callback: Callable[[VerifyResult], Any] | None = None,
    ) -> asyncio.Task[VerifyResult]:
        """Start a background shadow verification; returns the task."""

        async def runner() -> VerifyResult:
            result = await self.verify_safe(
                task, observation, action_result, epoch=epoch, history=history
            )
            if callback is not None:
                maybe = callback(result)
                if asyncio.iscoroutine(maybe):
                    await maybe
            return result

        task_obj = asyncio.create_task(runner())
        self._shadow_tasks.add(task_obj)
        task_obj.add_done_callback(self._shadow_tasks.discard)
        return task_obj

    async def drain(self) -> list[VerifyResult]:
        if not self._shadow_tasks:
            return []
        results = await asyncio.gather(*list(self._shadow_tasks), return_exceptions=True)
        return [r for r in results if isinstance(r, VerifyResult)]

    def cancel_shadow(self) -> int:
        count = 0
        for t in list(self._shadow_tasks):
            if not t.done():
                t.cancel()
                count += 1
        return count

    @property
    def shadow_count(self) -> int:
        return len(self._shadow_tasks)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return repr(value)
