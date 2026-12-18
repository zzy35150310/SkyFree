"""Motion decoding: Fitts-law duration, cubic Bezier path, 60-120Hz sampling."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class MotionPoint:
    x: float
    y: float
    t: float  # seconds from motion start

    def to_dict(self) -> dict:
        return {"x": round(self.x, 3), "y": round(self.y, 3), "t": round(self.t, 4)}


@dataclass(frozen=True, slots=True)
class MotionPlan:
    points: tuple[MotionPoint, ...]
    duration_s: float
    hz: int
    distance: float
    target_width: float

    @property
    def duration_ms(self) -> float:
        return self.duration_s * 1000.0

    def to_list(self) -> list[dict]:
        return [p.to_dict() for p in self.points]


def fitts_duration(
    distance: float,
    target_width: float = 40.0,
    *,
    a: float = 0.12,
    b: float = 0.14,
    min_duration: float = 0.08,
    max_duration: float = 1.5,
) -> float:
    """Fitts' law: MT = a + b * log2(D / W + 1), clamped to [min, max]."""
    if distance < 0:
        raise ValueError("distance must be >= 0")
    width = max(float(target_width), 1.0)
    if distance == 0:
        return min_duration
    mt = a + b * math.log2(distance / width + 1.0)
    return max(min_duration, min(max_duration, mt))


def cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
    y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
    return x, y


def _ease_in_out(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def plan_motion(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    target_width: float = 40.0,
    hz: int = 90,
    jitter: float = 0.5,
    rng: random.Random | None = None,
    bounds: tuple[float, float, float, float] | None = None,
) -> MotionPlan:
    """Generate a sampled cursor trajectory from start to end.

    hz must be within 60..120. The path uses a cubic Bezier with perpendicular
    control-point offset and small interior jitter; endpoints are exact.
    """
    if not 60 <= hz <= 120:
        raise ValueError(f"hz must be in 60..120, got {hz}")
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx, dy = ex - sx, ey - sy
    distance = math.hypot(dx, dy)
    duration = fitts_duration(distance, target_width)
    rng = rng or random.Random()

    if distance < 1e-9:
        p1 = p2 = (sx, sy)
    else:
        nx, ny = -dy / distance, dx / distance
        bend1 = rng.uniform(-0.12, 0.12) * distance
        bend2 = rng.uniform(-0.12, 0.12) * distance
        p1 = (sx + dx * 0.33 + nx * bend1, sy + dy * 0.33 + ny * bend1)
        p2 = (sx + dx * 0.67 + nx * bend2, sy + dy * 0.67 + ny * bend2)

    steps = max(1, int(round(duration * hz)))
    points: list[MotionPoint] = []
    for i in range(steps + 1):
        raw_t = i / steps
        t = raw_t * duration
        if i == 0:
            x, y = sx, sy
        elif i == steps:
            x, y = ex, ey
        else:
            u = _ease_in_out(raw_t)
            x, y = cubic_bezier((sx, sy), p1, p2, (ex, ey), u)
            if jitter > 0:
                taper = math.sin(math.pi * raw_t)
                x += rng.gauss(0.0, jitter) * taper
                y += rng.gauss(0.0, jitter) * taper
        if bounds is not None:
            min_x, min_y, max_x, max_y = bounds
            x = min(max(x, min_x), max_x)
            y = min(max(y, min_y), max_y)
        points.append(MotionPoint(x=x, y=y, t=t))
    return MotionPlan(
        points=tuple(points),
        duration_s=duration,
        hz=hz,
        distance=distance,
        target_width=target_width,
    )


def total_length(points: Sequence[MotionPoint]) -> float:
    return sum(
        math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)
        for i in range(1, len(points))
    )
