"""Screenshot assertions using PIL; mock metadata or real macOS screencapture."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from .base import AssertionContext, AssertionResult, Asserter


def _native_display_info(timeout: float) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        proc = subprocess.run(
            [
                "osascript",
                "-e",
                'tell application "Finder" to get bounds of window of desktop',
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            parts = [p.strip() for p in proc.stdout.strip().split(",")]
            if len(parts) == 4:
                info["logical_width"] = int(float(parts[2])) - int(float(parts[0]))
                info["logical_height"] = int(float(parts[3])) - int(float(parts[1]))
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    try:
        proc = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=max(timeout, 5.0),
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            displays = data.get("SPDisplaysDataType") or []
            info["display_count"] = len(displays)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return info


class ScreenshotAsserter(Asserter):
    type = "screenshot"

    def _load_image(self, ctx: AssertionContext) -> tuple[Image.Image | None, dict[str, Any], str]:
        meta: dict[str, Any] = {}
        if ctx.screenshot_provider is not None:
            provided = ctx.screenshot_provider()
            if isinstance(provided, Image.Image):
                return provided, meta, ""
            if isinstance(provided, (str, Path)):
                try:
                    return Image.open(provided).convert("RGB"), meta, ""
                except OSError as exc:
                    return None, meta, f"cannot open provided screenshot: {exc}"
        if ctx.mock is not None:
            meta = dict(getattr(ctx.mock, "screenshot_meta", {}) or {})
            raw_path = meta.get("path") or getattr(ctx.mock, "screenshot_path", None)
            if raw_path:
                path = ctx.resolve_path(str(raw_path))
                if path.exists():
                    try:
                        return Image.open(path).convert("RGB"), meta, ""
                    except OSError as exc:
                        return None, meta, f"cannot open mock screenshot: {exc}"
            return None, meta, "no mock screenshot captured"
        if sys.platform != "darwin":
            return None, meta, "screencapture is only available on macOS"
        out = Path(ctx.root) / "_eval_screenshot.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                ["screencapture", "-x", "-t", "png", str(out)],
                capture_output=True,
                text=True,
                timeout=ctx.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, meta, f"screencapture failed: {exc}"
        if proc.returncode != 0 or not out.exists():
            return None, meta, f"screencapture failed: {proc.stderr.strip()}"
        try:
            return Image.open(out).convert("RGB"), meta, ""
        except OSError as exc:
            return None, meta, f"cannot open captured screenshot: {exc}"

    def check(self, spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:
        image, meta, error = self._load_image(ctx)
        if image is None:
            return AssertionResult(self.type, False, error or "no screenshot", spec)
        width, height = image.size
        details: dict[str, Any] = {
            "width": width,
            "height": height,
            "meta": meta,
        }

        if "width" in spec and width != int(spec["width"]):
            return AssertionResult(
                self.type, False, f"width {width} != {spec['width']}", spec, details
            )
        if "height" in spec and height != int(spec["height"]):
            return AssertionResult(
                self.type, False, f"height {height} != {spec['height']}", spec, details
            )
        if "min_width" in spec and width < int(spec["min_width"]):
            return AssertionResult(
                self.type, False, f"width {width} < {spec['min_width']}", spec, details
            )
        if "min_height" in spec and height < int(spec["min_height"]):
            return AssertionResult(
                self.type, False, f"height {height} < {spec['min_height']}", spec, details
            )

        if spec.get("not_blank"):
            extrema = image.getextrema()
            blank = all(ch[0] == ch[1] for ch in extrema)
            details["blank"] = blank
            if blank:
                return AssertionResult(self.type, False, "screenshot is blank", spec, details)

        region = spec.get("region_color")
        if isinstance(region, dict):
            x, y = int(region.get("x", 0)), int(region.get("y", 0))
            w, h = int(region.get("w", 1)), int(region.get("h", 1))
            expected = region.get("rgb")
            tolerance = int(region.get("tolerance", 12))
            if x < 0 or y < 0 or x + w > width or y + h > height:
                return AssertionResult(
                    self.type,
                    False,
                    f"region ({x},{y},{w},{h}) out of bounds for {width}x{height}",
                    spec,
                    details,
                )
            crop = image.crop((x, y, x + w, y + h))
            pixels = list(crop.getdata())
            avg = tuple(sum(p[i] for p in pixels) / len(pixels) for i in range(3))
            details["region_avg"] = [round(v, 2) for v in avg]
            if expected is not None and len(expected) == 3:
                if any(abs(avg[i] - float(expected[i])) > tolerance for i in range(3)):
                    return AssertionResult(
                        self.type,
                        False,
                        f"region average {avg} != expected {expected} (tol {tolerance})",
                        spec,
                        details,
                    )

        display_info: dict[str, Any] = {}
        if "scale" in spec or "display_count" in spec:
            if meta:
                display_info.update(meta)
            if ctx.display_info_fn is not None:
                display_info.update(ctx.display_info_fn())
            elif ctx.mock is None and sys.platform == "darwin":
                display_info.update(_native_display_info(ctx.timeout))
        if "scale" in spec:
            scale = display_info.get("scale")
            if scale is None and display_info.get("logical_width"):
                logical = int(display_info["logical_width"])
                if logical > 0:
                    scale = round(width / logical, 2)
            if scale is None:
                return AssertionResult(
                    self.type, False, "cannot determine screenshot scale", spec, details
                )
            if abs(float(scale) - float(spec["scale"])) > 0.05:
                return AssertionResult(
                    self.type,
                    False,
                    f"scale {scale} != {spec['scale']}",
                    spec,
                    details,
                )
            details["scale"] = scale
        if "display_count" in spec:
            count = display_info.get("display_count")
            if count is None:
                return AssertionResult(
                    self.type, False, "cannot determine display count", spec, details
                )
            if int(count) < int(spec["display_count"]):
                return AssertionResult(
                    self.type,
                    False,
                    f"display_count {count} < {spec['display_count']}",
                    spec,
                    details,
                )
            details["display_count"] = count

        return AssertionResult(self.type, True, f"screenshot assertions passed ({width}x{height})", spec, details)
