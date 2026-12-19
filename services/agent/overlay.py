"""Screen annotation overlay client for ``thunder-agentd`` (Skydive-style "show me how").

Coordinates use the global top-left origin (CGEvent convention), matching the
native ``OverlayManager``.  The overlay window is transparent, click-through and
does not require Accessibility permission.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .adapters.base import BackendError
from .adapters.macos import find_agentd_binary
from .adapters.native import NativeClient

ANNOTATION_KINDS = ("box", "arrow", "label", "dot", "cursor")


class OverlayError(BackendError):
    """Raised when annotation parameters are invalid or the daemon call fails."""


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OverlayError(f"'{name}' must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise OverlayError(f"'{name}' must be a finite number, got {value!r}")
    return number


def _validate_color(color: Any) -> str | None:
    if color is None:
        return None
    if not isinstance(color, str) or not color.strip():
        raise OverlayError(f"'color' must be a non-empty string, got {color!r}")
    return color.strip()


def _validate_label(label: Any, name: str = "label") -> str | None:
    if label is None:
        return None
    if not isinstance(label, str):
        raise OverlayError(f"'{name}' must be a string, got {label!r}")
    return label


def _validate_screen(screen: Any) -> int | None:
    if screen is None:
        return None
    if isinstance(screen, bool) or not isinstance(screen, int) or screen < 0:
        raise OverlayError(f"'screen' must be a non-negative integer, got {screen!r}")
    return screen


def _base_fields(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("font_size", "line_width"):
        if key in item and item[key] is not None:
            out[key] = _finite_number(item[key], key)
            if out[key] <= 0:
                raise OverlayError(f"'{key}' must be > 0")
    color = _validate_color(item.get("color"))
    if color is not None:
        out["color"] = color
    screen = _validate_screen(item.get("screen"))
    if screen is not None:
        out["screen"] = screen
    return out


def make_box(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str | None = None,
    *,
    color: str | None = None,
    line_width: float | None = None,
    screen: int | None = None,
) -> dict[str, Any]:
    box_w = _finite_number(w, "w")
    box_h = _finite_number(h, "h")
    if box_w <= 0 or box_h <= 0:
        raise OverlayError("box requires w > 0 and h > 0")
    item: dict[str, Any] = {
        "kind": "box",
        "x": _finite_number(x, "x"),
        "y": _finite_number(y, "y"),
        "width": box_w,
        "height": box_h,
    }
    text = _validate_label(label)
    if text is not None:
        item["label"] = text
    item.update(_base_fields({"color": color, "line_width": line_width, "screen": screen}))
    return item


def make_arrow(
    from_x: float,
    from_y: float,
    to_x: float,
    to_y: float,
    *,
    color: str | None = None,
    line_width: float | None = None,
    screen: int | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "arrow",
        "from_x": _finite_number(from_x, "from_x"),
        "from_y": _finite_number(from_y, "from_y"),
        "to_x": _finite_number(to_x, "to_x"),
        "to_y": _finite_number(to_y, "to_y"),
    }
    item.update(_base_fields({"color": color, "line_width": line_width, "screen": screen}))
    return item


def make_label(
    x: float,
    y: float,
    text: str,
    *,
    color: str | None = None,
    font_size: float | None = None,
    screen: int | None = None,
) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise OverlayError("label requires non-empty 'text'")
    item: dict[str, Any] = {
        "kind": "label",
        "x": _finite_number(x, "x"),
        "y": _finite_number(y, "y"),
        "text": text,
    }
    item.update(_base_fields({"color": color, "font_size": font_size, "screen": screen}))
    return item


def make_dot(
    x: float,
    y: float,
    *,
    radius: float | None = None,
    label: str | None = None,
    color: str | None = None,
    screen: int | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "dot",
        "x": _finite_number(x, "x"),
        "y": _finite_number(y, "y"),
    }
    if radius is not None:
        r = _finite_number(radius, "radius")
        if r <= 0:
            raise OverlayError("'radius' must be > 0")
        item["radius"] = r
    text = _validate_label(label)
    if text is not None:
        item["label"] = text
    item.update(_base_fields({"color": color, "screen": screen}))
    return item


def make_cursor(
    x: float,
    y: float,
    *,
    label: str | None = None,
    color: str | None = None,
    font_size: float | None = None,
    screen: int | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "cursor",
        "x": _finite_number(x, "x"),
        "y": _finite_number(y, "y"),
    }
    text = _validate_label(label)
    if text is not None:
        item["label"] = text
    item.update(_base_fields({"color": color, "font_size": font_size, "screen": screen}))
    return item


def validate_annotation(item: Any) -> dict[str, Any]:
    """Validate and normalize one annotation dict for the ``overlay_show`` RPC."""
    if not isinstance(item, dict):
        raise OverlayError("annotation must be a dict")
    kind = item.get("kind")
    if not isinstance(kind, str) or kind.lower() not in ANNOTATION_KINDS:
        raise OverlayError(
            f"annotation 'kind' must be one of {', '.join(ANNOTATION_KINDS)}, got {kind!r}"
        )
    kind = kind.lower()
    if kind == "box":
        if "width" not in item and "w" in item:
            item = {**item, "width": item["w"]}
        if "height" not in item and "h" in item:
            item = {**item, "height": item["h"]}
        return make_box(
            item.get("x"),
            item.get("y"),
            item.get("width"),
            item.get("height"),
            item.get("label"),
            color=item.get("color"),
            line_width=item.get("line_width"),
            screen=item.get("screen"),
        )
    if kind == "arrow":
        return make_arrow(
            item.get("from_x", item.get("fromX")),
            item.get("from_y", item.get("fromY")),
            item.get("to_x", item.get("toX")),
            item.get("to_y", item.get("toY")),
            color=item.get("color"),
            line_width=item.get("line_width"),
            screen=item.get("screen"),
        )
    if kind == "label":
        return make_label(
            item.get("x"),
            item.get("y"),
            item.get("text", item.get("label")),
            color=item.get("color"),
            font_size=item.get("font_size"),
            screen=item.get("screen"),
        )
    if kind == "cursor":
        return make_cursor(
            item.get("x"),
            item.get("y"),
            label=item.get("label", item.get("text")),
            color=item.get("color"),
            font_size=item.get("font_size"),
            screen=item.get("screen"),
        )
    return make_dot(
        item.get("x"),
        item.get("y"),
        radius=item.get("radius"),
        label=item.get("label", item.get("text")),
        color=item.get("color"),
        screen=item.get("screen"),
    )


def validate_annotations(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, (list, tuple)):
        raise OverlayError("'annotations' must be a list of annotation dicts")
    return [validate_annotation(item) for item in items]


class OverlayClient:
    """Thin wrapper around ``NativeClient`` for ``overlay_show`` / ``overlay_clear``."""

    def __init__(
        self,
        client: NativeClient | None = None,
        *,
        binary: str | Path | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.timeout_s = float(timeout_s)
        if client is not None:
            self.client = client
            self._owns_client = False
            return
        path = find_agentd_binary(binary)
        if path is None:
            raise OverlayError(
                "thunder-agentd binary not found. Build it with "
                "`swift build --package-path native` or set THUNDER_AGENTD_BIN."
            )
        self.client = NativeClient(binary=path, timeout_s=self.timeout_s, max_restarts=0)
        self._owns_client = True

    @staticmethod
    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        label: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return make_box(x, y, w, h, label, **kwargs)

    @staticmethod
    def arrow(
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return make_arrow(from_x, from_y, to_x, to_y, **kwargs)

    @staticmethod
    def label(x: float, y: float, text: str, **kwargs: Any) -> dict[str, Any]:
        return make_label(x, y, text, **kwargs)

    @staticmethod
    def dot(x: float, y: float, **kwargs: Any) -> dict[str, Any]:
        return make_dot(x, y, **kwargs)

    @staticmethod
    def cursor(x: float, y: float, **kwargs: Any) -> dict[str, Any]:
        return make_cursor(x, y, **kwargs)

    def show_cursor(
        self,
        x: float,
        y: float,
        *,
        id: str = "agent",
        label: str | None = None,
        color: str | None = None,
        font_size: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "id": id,
            "x": _finite_number(x, "x"),
            "y": _finite_number(y, "y"),
        }
        if label is not None:
            params["label"] = _validate_label(label)
        if color is not None:
            params["color"] = _validate_color(color)
        if font_size is not None:
            params["font_size"] = _finite_number(font_size, "font_size")
        try:
            return self.client.request("overlay_cursor", params, timeout_s=self.timeout_s)
        except BackendError as exc:
            raise OverlayError(f"overlay_cursor failed: {exc}") from exc

    def animate_cursor(
        self,
        points: list[tuple[float, float]],
        *,
        id: str = "agent",
        duration_ms: int = 300,
        label: str | None = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        if not points:
            raise OverlayError("animate_cursor requires at least one point")
        normalized = [
            {"x": _finite_number(x, "x"), "y": _finite_number(y, "y")} for x, y in points
        ]
        params: dict[str, Any] = {
            "id": id,
            "points": normalized,
            "duration_ms": int(max(0, duration_ms)),
        }
        if label is not None:
            params["label"] = _validate_label(label)
        if color is not None:
            params["color"] = _validate_color(color)
        try:
            return self.client.request("overlay_cursor_animate", params, timeout_s=self.timeout_s)
        except BackendError as exc:
            raise OverlayError(f"overlay_cursor_animate failed: {exc}") from exc

    def clear_cursors(self) -> dict[str, Any]:
        try:
            return self.client.request("overlay_cursors_clear", timeout_s=self.timeout_s)
        except BackendError as exc:
            raise OverlayError(f"overlay_cursors_clear failed: {exc}") from exc

    def show_annotations(
        self,
        items: list[dict[str, Any]],
        duration_ms: int | None = None,
    ) -> dict[str, Any]:
        annotations = validate_annotations(items)
        params: dict[str, Any] = {"annotations": annotations}
        if duration_ms is not None:
            if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms < 0:
                raise OverlayError("'duration_ms' must be a non-negative integer")
            params["duration_ms"] = duration_ms
        try:
            return self.client.request("overlay_show", params, timeout_s=self.timeout_s)
        except BackendError as exc:
            raise OverlayError(f"overlay_show failed: {exc}") from exc

    def clear(self) -> dict[str, Any]:
        try:
            return self.client.request("overlay_clear", timeout_s=self.timeout_s)
        except BackendError as exc:
            raise OverlayError(f"overlay_clear failed: {exc}") from exc

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "OverlayClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
