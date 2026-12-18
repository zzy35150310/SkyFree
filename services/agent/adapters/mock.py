"""In-memory mock screen and action executor with scriptable frame changes."""
from __future__ import annotations

import copy
from typing import Any, Callable

from PIL import Image, ImageDraw

ChangeSpec = dict[str, Any] | Callable[[Image.Image, int], Image.Image]


class MockScreen:
    """In-memory RGB screen.

    The first ``capture()`` returns the initial background (so frame 0 is a
    stable baseline). Subsequent captures apply one scripted change each, so
    ``runtime.diff`` sees a deterministic changed region.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        *,
        background: tuple[int, int, int] = (240, 240, 240),
        changes: list[ChangeSpec] | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("screen dimensions must be positive")
        self.width = width
        self.height = height
        self.background = background
        self.frame_id = 0
        self.capture_count = 0
        self._frame = Image.new("RGB", (width, height), background)
        self._changes: list[ChangeSpec] = list(changes) if changes is not None else [
            {"region": (80, 70, 120, 44), "color": (40, 110, 220)},
            {"region": (260, 150, 140, 56), "color": (220, 80, 60)},
        ]
        self._change_index = 0

    def apply_change(self, spec: ChangeSpec) -> None:
        """Apply a change dict or callable to the current frame."""
        if callable(spec):
            result = spec(self._frame.copy(), self.capture_count)
            if isinstance(result, Image.Image):
                self._frame = result.convert("RGB")
            return
        region = spec.get("region") or spec.get("rect") or (0, 0, 40, 40)
        x, y, w, h = (int(v) for v in region)
        color = tuple(spec.get("color", (30, 30, 30)))
        draw = ImageDraw.Draw(self._frame)
        draw.rectangle([x, y, x + max(1, w) - 1, y + max(1, h) - 1], fill=color)
        if spec.get("label"):
            draw.text((x + 4, y + 4), str(spec["label"]), fill=(255, 255, 255))

    def capture(self) -> Image.Image:
        if self.capture_count > 0 and self._change_index < len(self._changes):
            self.apply_change(self._changes[self._change_index])
            self._change_index += 1
        self.capture_count += 1
        frame = self._frame.copy()
        self.frame_id += 1
        return frame

    def snapshot(self) -> Image.Image:
        return self._frame.copy()

    def close(self) -> None:
        return None


class MockActionBackend:
    """Records executed actions and optionally mutates the mock screen."""

    def __init__(
        self,
        screen: MockScreen | None = None,
        *,
        on_execute: Callable[[dict[str, Any]], Any] | None = None,
        fail_on: set[str] | None = None,
    ) -> None:
        self.screen = screen
        self.on_execute = on_execute
        self.fail_on = set(fail_on or ())
        self.executed: list[dict[str, Any]] = []

    def execute(self, action: dict[str, Any], *, epoch: int | None = None) -> dict[str, Any]:
        record = copy.deepcopy(action)
        record["epoch"] = epoch
        self.executed.append(record)
        if self.on_execute is not None:
            self.on_execute(record)
        action_type = str(action.get("type", "noop"))
        if action_type in self.fail_on:
            return {
                "ok": False,
                "backend": "mock",
                "error": f"scripted failure for {action_type}",
                "action": record,
            }
        if (
            self.screen is not None
            and hasattr(self.screen, "apply_change")
            and action_type in ("click", "double_click", "right_click")
        ):
            x = int(action.get("x", self.screen.width // 2))
            y = int(action.get("y", self.screen.height // 2))
            color = (20, 160, 90) if action_type == "click" else (160, 60, 200)
            self.screen.apply_change(
                {"region": (max(0, x - 6), max(0, y - 6), 12, 12), "color": color}
            )
        return {
            "ok": True,
            "backend": "mock",
            "action": record,
            "index": len(self.executed),
        }

    def close(self) -> None:
        return None
