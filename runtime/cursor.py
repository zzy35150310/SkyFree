"""Multi virtual cursor manager: region claims, conflicts, scheduling.

Rules:
  * bbox overlap between different cursors => conflict (must serialize)
  * same window => serial even for different cursors
  * AX (accessibility) actions run in parallel per cursor lane
  * CGEvent actions are serialized through one global queue
  * user takeover pauses every cursor
  * per-cursor rate limiting via token bucket
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal

Backend = Literal["ax", "cg"]
BBox = tuple[int, int, int, int]


def bbox_overlap(a: BBox, b: BBox) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def bbox_iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


@dataclass
class VirtualCursor:
    id: str
    position: tuple[float, float] = (0.0, 0.0)
    backend: Backend = "cg"
    max_actions_per_second: float = 8.0
    burst: int = 2
    active: bool = True
    limiter: "RateLimiter" = field(init=False)

    def __post_init__(self) -> None:
        self.limiter = RateLimiter(rate=self.max_actions_per_second, burst=self.burst)


class RateLimiter:
    """Token bucket with deterministic virtual time."""

    def __init__(self, rate: float, burst: int = 2) -> None:
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        self.rate = rate
        self.capacity = float(burst)
        self.tokens = float(burst)
        self.last_time: float | None = None

    def _refill(self, now: float) -> None:
        if self.last_time is None:
            self.last_time = now
            return
        if now <= self.last_time:
            return
        elapsed = now - self.last_time
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_time = now

    def next_slot(self, now: float) -> float:
        """Return earliest time >= now with a token available, and consume it."""
        if self.last_time is None:
            self.last_time = now
        base = max(now, self.last_time)
        self._refill(base)
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return base
        wait = (1.0 - self.tokens) / self.rate
        slot = base + wait
        self._refill(slot)
        self.tokens = max(0.0, self.tokens - 1.0)
        return slot


@dataclass(frozen=True)
class RegionClaim:
    cursor_id: str
    region_id: str
    bbox: BBox
    window_id: str | None = None


@dataclass(frozen=True)
class ActionRequest:
    action_id: str
    cursor_id: str | None = None
    region_id: str | None = None
    bbox: BBox | None = None
    window_id: str | None = None
    backend: Backend = "cg"
    duration_s: float = 0.15
    code: int = 0
    priority: int = 0


@dataclass(frozen=True)
class Conflict:
    kind: Literal["bbox_overlap", "same_window"]
    action_a: str
    action_b: str
    detail: str


@dataclass(frozen=True)
class ScheduledAction:
    action: ActionRequest
    cursor_id: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class Lane:
    lane_id: str
    kind: Backend
    cursor_id: str | None
    entries: tuple[ScheduledAction, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SchedulePlan:
    lanes: tuple[Lane, ...]
    entries: tuple[ScheduledAction, ...]
    conflicts: tuple[Conflict, ...]
    paused: bool = False

    @property
    def total_duration_s(self) -> float:
        if not self.entries:
            return 0.0
        return max(e.end_s for e in self.entries)


class CursorConflictError(RuntimeError):
    def __init__(self, conflicts: list[Conflict]) -> None:
        self.conflicts = conflicts
        super().__init__(f"{len(conflicts)} cursor conflict(s)")


class CursorManager:
    def __init__(self) -> None:
        self._cursors: dict[str, VirtualCursor] = {}
        self._claims: dict[str, RegionClaim] = {}
        self._user_takeover = False

    @property
    def paused(self) -> bool:
        return self._user_takeover

    def add_cursor(self, cursor: VirtualCursor) -> VirtualCursor:
        if cursor.id in self._cursors:
            raise ValueError(f"cursor already exists: {cursor.id}")
        self._cursors[cursor.id] = cursor
        return cursor

    def remove_cursor(self, cursor_id: str) -> None:
        self._cursors.pop(cursor_id, None)
        for rid in [r for r, c in self._claims.items() if c.cursor_id == cursor_id]:
            del self._claims[rid]

    def cursor(self, cursor_id: str) -> VirtualCursor:
        return self._cursors[cursor_id]

    @property
    def cursor_ids(self) -> list[str]:
        return list(self._cursors)

    def set_user_takeover(self, active: bool) -> None:
        self._user_takeover = active

    def resume(self) -> None:
        self._user_takeover = False

    def claims(self) -> list[RegionClaim]:
        return list(self._claims.values())

    def detect_conflicts(self, requests: Iterable[ActionRequest]) -> list[Conflict]:
        reqs = list(requests)
        out: list[Conflict] = []
        for i in range(len(reqs)):
            for j in range(i + 1, len(reqs)):
                a, b = reqs[i], reqs[j]
                if a.bbox is not None and b.bbox is not None and bbox_overlap(a.bbox, b.bbox):
                    out.append(
                        Conflict(
                            kind="bbox_overlap",
                            action_a=a.action_id,
                            action_b=b.action_id,
                            detail=f"bbox {a.bbox} overlaps {b.bbox}",
                        )
                    )
                elif a.window_id is not None and a.window_id == b.window_id:
                    out.append(
                        Conflict(
                            kind="same_window",
                            action_a=a.action_id,
                            action_b=b.action_id,
                            detail=f"window {a.window_id} is serial",
                        )
                    )
        return out

    def claim(
        self,
        cursor_id: str,
        region_id: str,
        bbox: BBox,
        window_id: str | None = None,
    ) -> RegionClaim:
        if cursor_id not in self._cursors:
            raise KeyError(f"unknown cursor: {cursor_id}")
        new = RegionClaim(cursor_id=cursor_id, region_id=region_id, bbox=bbox, window_id=window_id)
        conflicts: list[Conflict] = []
        for existing in self._claims.values():
            if existing.region_id == region_id and existing.cursor_id == cursor_id:
                continue
            if existing.cursor_id == cursor_id:
                continue
            if bbox_overlap(existing.bbox, bbox):
                conflicts.append(
                    Conflict(
                        kind="bbox_overlap",
                        action_a=existing.region_id,
                        action_b=region_id,
                        detail=f"claim bbox {existing.bbox} overlaps {bbox}",
                    )
                )
            elif window_id is not None and existing.window_id == window_id:
                conflicts.append(
                    Conflict(
                        kind="same_window",
                        action_a=existing.region_id,
                        action_b=region_id,
                        detail=f"window {window_id} is serial",
                    )
                )
        if conflicts:
            raise CursorConflictError(conflicts)
        self._claims[region_id] = new
        return new

    def release(self, region_id: str) -> None:
        self._claims.pop(region_id, None)

    def release_cursor(self, cursor_id: str) -> None:
        for rid in [r for r, c in self._claims.items() if c.cursor_id == cursor_id]:
            del self._claims[rid]

    def _assign_cursor(self, req: ActionRequest) -> str:
        if req.cursor_id is not None:
            if req.cursor_id not in self._cursors:
                raise KeyError(f"unknown cursor: {req.cursor_id}")
            return req.cursor_id
        if not self._cursors:
            raise ValueError("no cursors registered")
        # Prefer an active cursor with matching backend, else any active cursor.
        for c in self._cursors.values():
            if c.active and c.backend == req.backend:
                return c.id
        for c in self._cursors.values():
            if c.active:
                return c.id
        raise ValueError("no active cursor available")

    def plan(
        self,
        requests: Iterable[ActionRequest],
        *,
        start_time: float = 0.0,
    ) -> SchedulePlan:
        reqs = sorted(requests, key=lambda r: (-r.priority, r.action_id))
        conflicts = self.detect_conflicts(reqs)
        if self._user_takeover:
            return SchedulePlan(lanes=(), entries=(), conflicts=tuple(conflicts), paused=True)

        # Snapshot rate limiter state so planning is repeatable.
        limiter_state = {
            cid: (c.limiter.tokens, c.limiter.last_time)
            for cid, c in self._cursors.items()
        }
        try:
            return self._plan_inner(reqs, conflicts, start_time)
        finally:
            for cid, (tokens, last_time) in limiter_state.items():
                self._cursors[cid].limiter.tokens = tokens
                self._cursors[cid].limiter.last_time = last_time

    def _plan_inner(
        self,
        reqs: list[ActionRequest],
        conflicts: list[Conflict],
        start_time: float,
    ) -> SchedulePlan:

        # conflict graph: action_id -> set(action_id)
        conflict_map: dict[str, set[str]] = {}
        for c in conflicts:
            conflict_map.setdefault(c.action_a, set()).add(c.action_b)
            conflict_map.setdefault(c.action_b, set()).add(c.action_a)

        # Per-cursor availability for AX, global availability for CG, per-cursor rate limit.
        cursor_avail: dict[str, float] = {cid: start_time for cid in self._cursors}
        cg_avail = start_time
        cursor_last_end: dict[str, float] = {}
        scheduled: dict[str, ScheduledAction] = {}
        entries: list[ScheduledAction] = []

        for req in reqs:
            cid = self._assign_cursor(req)
            cursor = self._cursors[cid]
            duration = max(0.0, float(req.duration_s))
            earliest = start_time
            if req.backend == "cg":
                earliest = max(earliest, cg_avail)
            else:
                earliest = max(earliest, cursor_avail.get(cid, start_time))
            # Same cursor serial lane.
            if cid in cursor_last_end and req.backend == "ax":
                earliest = max(earliest, cursor_last_end[cid])
            # Rate limit for this cursor.
            earliest = max(earliest, cursor.limiter.next_slot(earliest))
            # Conflicting actions must finish before we start.
            for other_id in conflict_map.get(req.action_id, ()):
                other = scheduled.get(other_id)
                if other is not None:
                    earliest = max(earliest, other.end_s)
            start = earliest
            end = start + duration
            entry = ScheduledAction(action=req, cursor_id=cid, start_s=start, end_s=end)
            scheduled[req.action_id] = entry
            entries.append(entry)
            cursor_last_end[cid] = max(cursor_last_end.get(cid, start_time), end)
            if req.backend == "cg":
                cg_avail = max(cg_avail, end)
            else:
                cursor_avail[cid] = max(cursor_avail.get(cid, start_time), end)

        entries.sort(key=lambda e: (e.start_s, e.action.action_id))
        return SchedulePlan(
            lanes=self._build_lanes(entries),
            entries=tuple(entries),
            conflicts=tuple(conflicts),
            paused=False,
        )

    @staticmethod
    def _build_lanes(entries: list[ScheduledAction]) -> tuple[Lane, ...]:
        ax_by_cursor: dict[str, list[ScheduledAction]] = {}
        cg_entries: list[ScheduledAction] = []
        for e in entries:
            if e.action.backend == "cg":
                cg_entries.append(e)
            else:
                ax_by_cursor.setdefault(e.cursor_id, []).append(e)
        lanes: list[Lane] = []
        if cg_entries:
            lanes.append(
                Lane(
                    lane_id="cg-global",
                    kind="cg",
                    cursor_id=None,
                    entries=tuple(sorted(cg_entries, key=lambda e: e.start_s)),
                )
            )
        for cid in sorted(ax_by_cursor):
            lanes.append(
                Lane(
                    lane_id=f"ax-{cid}",
                    kind="ax",
                    cursor_id=cid,
                    entries=tuple(sorted(ax_by_cursor[cid], key=lambda e: e.start_s)),
                )
            )
        return tuple(lanes)
