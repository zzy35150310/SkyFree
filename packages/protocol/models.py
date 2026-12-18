"""Pydantic models mirroring the JSON Schemas in this directory."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(ge=1)
    h: int = Field(ge=1)
    window_id: str | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    kind: str | None = None

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def area(self) -> int:
        return self.w * self.h


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    dhash: int | None = Field(default=None, ge=0)
    focused_window: str | None = None
    regions: list[Region] = Field(default_factory=list, max_length=12)
    cursor_ids: list[str] = Field(default_factory=list)
    user_takeover: bool = False


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str
    code: int = Field(ge=0, le=4095)
    cursor_id: str | None = None
    region_id: str | None = None
    wait_ms: int = Field(default=0, ge=0, le=60000)
    confirm_required: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    run_id: str
    epoch: int = Field(ge=0)
    type: Literal[
        "run_started",
        "state_changed",
        "observation",
        "plan",
        "action",
        "verify",
        "confirm_requested",
        "confirm_resolved",
        "budget_updated",
        "budget_exceeded",
        "run_paused",
        "run_resumed",
        "run_cancelled",
        "run_done",
        "error",
    ]
    timestamp_ms: float = Field(ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)


class Confirm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_id: str
    run_id: str
    epoch: int | None = Field(default=None, ge=0)
    action_code: int = Field(ge=0, le=4095)
    reason: str
    risk: Literal["low", "medium", "high", "critical"]
    status: Literal["pending", "approved", "denied", "expired"] = "pending"
    expires_at_ms: float | None = Field(default=None, ge=0)
