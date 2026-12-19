"""Continuous screen video stream → compact digest for the big model.

The small local layer watches the screen continuously (background thread), keeps
a short ring buffer of thumbnails, runs local change detection (dHash + grid
MSE from ``runtime.diff``) and a tiny rule-based frame-intent tagger (or an
injected local FIM predictor).  The big planner model never receives raw video:
it receives a short text timeline plus a contact-sheet "video strip" image
(oldest keyframe → newest) that sits next to the live screenshot.

Pure stdlib + PIL; fully unit-testable with a fake screen backend.
"""
from __future__ import annotations

import base64
import io
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from runtime.diff import diff_frames

__all__ = [
    "FrameSample",
    "LocalIntentTagger",
    "ContinuousVideoStream",
    "build_video_strip",
    "summarize_samples",
]


@dataclass
class FrameSample:
    seq: int
    t: float  # time.monotonic()
    thumb: Image.Image
    change: float  # fraction of changed tiles, 0..1
    hamming: int
    regions: tuple[tuple[float, float, float, float], ...]  # normalized x,y,w,h
    intent: str
    is_keyframe: bool = False


class LocalIntentTagger:
    """Tiny local frame-intent model (no torch needed).

    A deterministic kinematic tagger over the change signal: it looks at how
    much of the screen changed, where, and how fast, and emits one of a small
    intent vocabulary so the big model gets cheap semantic hints.
    """

    VOCAB = (
        "idle",
        "typing",
        "click",
        "scroll",
        "appear",
        "disappear",
        "focus",
        "text_change",
        "scene_change",
        "loading",
    )

    def __init__(self, history: int = 6) -> None:
        self._recent: deque[tuple[float, tuple[tuple[float, float, float, float], ...]]] = deque(maxlen=history)
        self._spots: deque[tuple[float, float]] = deque(maxlen=6)

    def tag(
        self,
        *,
        change: float,
        regions: tuple[tuple[float, float, float, float], ...],
        prev_change: float,
        had_prev: bool,
    ) -> str:
        if not had_prev or change <= 0.0:
            return "idle"
        if change >= 0.45:
            return "scene_change"
        # Wide, thin region band spanning most of the width → scroll.
        if regions:
            x, y, w, h = max(regions, key=lambda r: r[2] * r[3])
            if w >= 0.6 and h <= 0.45 and change < 0.45:
                return "scroll"
            # Small isolated spot → click / focus.
            if w * h <= 0.02:
                # A burst of small spots at different places reads as typing.
                self._spots.append((x, y))
                distinct = {(round(sx, 1), round(sy, 1)) for sx, sy in self._spots}
                if len(distinct) >= 3 and prev_change > 0.002:
                    return "typing"
                return "click"
            # Medium localised change: sustained → typing, sudden → appear/focus.
            if prev_change > 0.003 and change < 0.2:
                return "typing"
            if w * h >= 0.08:
                return "appear"
        return "text_change"


def _norm_regions(regions: Any, width: float, height: float) -> tuple[tuple[float, float, float, float], ...]:
    out: list[tuple[float, float, float, float]] = []
    for r in regions or ():
        try:
            x, y, w, h = float(r.x), float(r.y), float(r.w), float(r.h)
        except Exception:
            try:
                x, y, w, h = (float(v) for v in r)
            except Exception:
                continue
        if width <= 0 or height <= 0:
            continue
        out.append((round(x / width, 3), round(y / height, 3), round(w / width, 3), round(h / height, 3)))
    return tuple(out)


def _region_label(regions: tuple[tuple[float, float, float, float], ...]) -> str:
    if not regions:
        return "-"
    x, y, w, h = max(regions, key=lambda r: r[2] * r[3])
    cx, cy = x + w / 2.0, y + h / 2.0
    horiz = "左" if cx < 0.34 else ("右" if cx > 0.66 else "中")
    vert = "上" if cy < 0.34 else ("下" if cy > 0.66 else "中")
    if horiz == "中" and vert == "中":
        return "中央"
    return f"{horiz}{vert}"


def summarize_samples(
    samples: list[FrameSample],
    *,
    now: float | None = None,
    fps: float = 0.0,
    max_events: int = 10,
) -> dict[str, Any]:
    """Compress buffered samples into a text timeline + stats for the LLM."""
    if not samples:
        return {
            "duration_s": 0.0,
            "fps": round(float(fps), 2),
            "frames": 0,
            "changes": 0,
            "keyframes": 0,
            "stable_s": 0.0,
            "summary": "连续视频：暂无画面样本",
            "timeline": [],
        }
    now = time.monotonic() if now is None else now
    t0 = samples[0].t
    duration = max(0.0, samples[-1].t - t0)
    changed = [s for s in samples if s.change > 0.004]
    keyframes = [s for s in samples if s.is_keyframe]
    last_change_t = changed[-1].t if changed else t0
    stable_s = max(0.0, now - last_change_t)
    # Collapse consecutive samples with the same intent into events.
    events: list[dict[str, Any]] = []
    for s in changed:
        rel = round(s.t - now, 1)
        if events and events[-1]["intent"] == s.intent and (s.t - samples[0].t) >= 0:
            # merge near-duplicate consecutive events of same intent
            if abs(rel - events[-1]["t"]) < 1.0:
                events[-1]["change"] = max(events[-1]["change"], round(s.change, 2))
                continue
        events.append(
            {
                "t": rel,
                "change": round(s.change, 2),
                "intent": s.intent,
                "region": _region_label(s.regions),
                "regions": [list(r) for r in s.regions[:3]],
            }
        )
    events = events[-max_events:]
    total = len(samples)
    changed_n = len(changed)
    parts = [
        f"最近 {duration:.1f}s 连续视频（本地小模型 {fps:.1f}fps 采样 {total} 帧，检测到 {changed_n} 次变化）"
    ]
    for e in events:
        parts.append(f"t={e['t']}s {e['intent']} 变化{e['change']:.0%} 区域:{e['region']}")
    if not events:
        parts.append("整段时间画面无变化")
    parts.append(f"距上次变化 {stable_s:.1f}s，当前意图={samples[-1].intent}")
    return {
        "duration_s": round(duration, 2),
        "fps": round(float(fps), 2),
        "frames": total,
        "changes": changed_n,
        "keyframes": len(keyframes),
        "stable_s": round(stable_s, 2),
        "last_intent": samples[-1].intent,
        "summary": "；".join(parts),
        "timeline": events,
    }


def build_video_strip(
    samples: list[FrameSample],
    *,
    max_frames: int = 6,
    cols: int = 3,
    label_height: int = 16,
    gap: int = 4,
    background: tuple[int, int, int] = (18, 18, 22),
) -> Image.Image | None:
    """Compose a contact sheet (oldest → newest) with timestamp labels."""
    if not samples:
        return None
    # Pick keyframes first, then fill evenly with recent frames; keep order.
    chosen_idx: list[int] = sorted({0, len(samples) - 1})
    for i, s in enumerate(samples):
        if s.is_keyframe and i not in chosen_idx:
            chosen_idx.append(i)
    chosen_idx = sorted(chosen_idx)
    if len(chosen_idx) > max_frames:
        # keep newest + spread the rest
        step = (len(chosen_idx) - 1) / (max_frames - 1)
        chosen_idx = sorted({chosen_idx[round(k * step)] for k in range(max_frames)})
    if len(chosen_idx) < max_frames and len(samples) > len(chosen_idx):
        need = max_frames - len(chosen_idx)
        step = max(1, len(samples) // (need + 1))
        for k in range(1, need + 1):
            idx = min(len(samples) - 1, k * step)
            if idx not in chosen_idx:
                chosen_idx.append(idx)
        chosen_idx = sorted(chosen_idx)[:max_frames]
    picks = [samples[i] for i in chosen_idx]
    if not picks:
        return None
    tw, th = picks[0].thumb.size
    cell_h = th + label_height
    rows = (len(picks) + cols - 1) // cols
    width = cols * tw + (cols + 1) * gap
    height = rows * cell_h + (rows + 1) * gap
    sheet = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(sheet)
    newest_t = picks[-1].t
    for i, s in enumerate(picks):
        r, c = divmod(i, cols)
        x = gap + c * (tw + gap)
        y = gap + r * (cell_h + gap)
        sheet.paste(s.thumb, (x, y))
        rel = s.t - newest_t
        label = f"t={rel:+.1f}s {s.intent}"[: max(8, tw // 7)]
        draw.text((x + 2, y + th + 2), label, fill=(230, 230, 235))
    return sheet


class ContinuousVideoStream:
    """Background continuous capture with ring buffer + digest builder."""

    def __init__(
        self,
        screen: Any,
        *,
        fps: float = 2.0,
        window_s: float = 6.0,
        thumb_width: int = 160,
        keyframe_change: float = 0.22,
        strip_max_frames: int = 6,
        predictor: Any | None = None,
        capture_format: str = "jpeg",
        max_buffer: int = 96,
    ) -> None:
        self.screen = screen
        self.fps = max(0.2, float(fps))
        self.window_s = max(1.0, float(window_s))
        self.thumb_width = int(thumb_width)
        self.keyframe_change = float(keyframe_change)
        self.strip_max_frames = int(strip_max_frames)
        self.predictor = predictor
        self.capture_format = capture_format
        self._samples: deque[FrameSample] = deque(maxlen=max_buffer)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        self._capture_errors = 0
        self.last_error: str | None = None
        self._tagger = LocalIntentTagger()

    # ---- lifecycle ---------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="continuous-video", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._thread = None

    # ---- capture loop ------------------------------------------------------
    def _capture_thumb(self) -> Image.Image:
        try:
            frame = self.screen.capture(include_base64=False, format=self.capture_format)
        except TypeError:
            frame = self.screen.capture()
        if not isinstance(frame, Image.Image):
            frame = Image.fromarray(frame)
        frame = frame.convert("RGB")
        w, h = frame.size
        new_w = min(self.thumb_width, max(32, w))
        new_h = max(16, int(round(h * (new_w / float(w)))))
        return frame.resize((new_w, new_h), Image.BILINEAR)

    def _run(self) -> None:
        period = 1.0 / self.fps
        prev: Image.Image | None = None
        prev_intent = "idle"
        prev_change = 0.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                thumb = self._capture_thumb()
            except Exception as exc:  # noqa: BLE001 - capture failures are recorded
                self._capture_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._stop.wait(min(1.0, period))
                continue
            seq = self._seq
            self._seq += 1
            now = time.monotonic()
            if prev is None:
                sample = FrameSample(seq=seq, t=now, thumb=thumb, change=0.0, hamming=0,
                                     regions=(), intent="idle", is_keyframe=False)
            else:
                try:
                    diff = diff_frames(prev, thumb, mse_threshold=0.004, min_area=4, padding=1, merge_gap=1)
                except Exception:
                    diff = None
                if diff is None:
                    sample = FrameSample(seq=seq, t=now, thumb=thumb, change=0.0, hamming=0,
                                         regions=(), intent="idle", is_keyframe=False)
                else:
                    tiles_total = 16 * 9
                    change = min(1.0, len(diff.tiles) / float(tiles_total)) if diff.changed else 0.0
                    regions = _norm_regions(diff.regions, thumb.width, thumb.height)
                    intent = self._intent_for(thumb, change=change, regions=regions,
                                              prev_change=prev_change)
                    prev_change = change
                    prev_intent = intent
                    is_key = change >= self.keyframe_change
                    sample = FrameSample(seq=seq, t=now, thumb=thumb, change=round(change, 4),
                                         hamming=int(diff.dhash_hamming), regions=regions,
                                         intent=intent, is_keyframe=is_key)
            prev = thumb
            with self._lock:
                self._samples.append(sample)
                self._prune_locked(now)
            elapsed = time.monotonic() - started
            self._stop.wait(max(0.0, period - elapsed))

    def _intent_for(
        self,
        thumb: Image.Image,
        *,
        change: float,
        regions: tuple[tuple[float, float, float, float], ...],
        prev_change: float,
    ) -> str:
        # Injected local FIM / classifier takes priority when present.
        if self.predictor is not None:
            try:
                result = self.predictor.predict(thumb)
                intent = (result or {}).get("intent")
                if isinstance(intent, str) and intent:
                    return intent
            except Exception:
                pass
        return self._tagger.tag(change=change, regions=regions, prev_change=prev_change,
                                had_prev=True)

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_s
        while len(self._samples) > 2 and self._samples[1].t < cutoff:
            self._samples.popleft()

    # ---- digests -----------------------------------------------------------
    def samples(self) -> list[FrameSample]:
        with self._lock:
            return list(self._samples)

    def digest(self, *, strip_path: str | Path | None = None, include_strip_base64: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        samples = self.samples()
        # Actual effective fps over the window.
        fps = self.fps
        if len(samples) >= 2:
            span = samples[-1].t - samples[0].t
            if span > 0.2:
                fps = (len(samples) - 1) / span
        summary = summarize_samples(samples, now=now, fps=fps)
        strip_path_out: str | None = None
        strip_b64: str | None = None
        if strip_path is not None:
            sheet = build_video_strip(samples, max_frames=self.strip_max_frames)
            if sheet is not None:
                target = Path(strip_path).expanduser()
                target.parent.mkdir(parents=True, exist_ok=True)
                sheet.save(target, format="PNG")
                strip_path_out = str(target)
        elif include_strip_base64:
            sheet = build_video_strip(samples, max_frames=self.strip_max_frames)
            if sheet is not None:
                buf = io.BytesIO()
                sheet.save(buf, format="PNG")
                strip_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        summary["strip_path"] = strip_path_out
        if strip_b64 is not None:
            summary["strip_base64"] = strip_b64
        summary["capture_errors"] = self._capture_errors
        summary["running"] = self.running
        return summary