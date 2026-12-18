"""24fps frame differencing: dHash fast gate + 16x9 tile MSE + region merging.

Pure Python / stdlib only so it can run without macOS APIs or native deps.
Inputs may be:
  * GrayFrame(width, height, data: bytes)
  * PIL.Image.Image (converted with convert("L"))
  * tuple (width, height, bytes)
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GrayFrame:
    width: int
    height: int
    data: bytes

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("frame dimensions must be positive")
        if len(self.data) != self.width * self.height:
            raise ValueError(
                f"data length {len(self.data)} != {self.width}x{self.height}"
            )

    @classmethod
    def from_bytes(cls, width: int, height: int, data: bytes) -> "GrayFrame":
        return cls(width=width, height=height, data=bytes(data))

    def to_pil(self):
        from PIL import Image

        return Image.frombytes("L", (self.width, self.height), self.data)


def to_gray(frame: Any) -> GrayFrame:
    """Normalize a frame-like object into GrayFrame."""
    if isinstance(frame, GrayFrame):
        return frame
    if isinstance(frame, tuple) and len(frame) == 3:
        w, h, data = frame
        return GrayFrame(int(w), int(h), bytes(data))
    if hasattr(frame, "convert") and hasattr(frame, "size"):
        img = frame.convert("L")
        w, h = img.size
        return GrayFrame(w, h, img.tobytes())
    if hasattr(frame, "width") and hasattr(frame, "height") and hasattr(frame, "data"):
        return GrayFrame(int(frame.width), int(frame.height), bytes(frame.data))
    raise TypeError(f"unsupported frame type: {type(frame)!r}")


@dataclass(frozen=True, slots=True)
class Region:
    x: int
    y: int
    w: int
    h: int
    tile_count: int = 0
    mean_mse: float = 0.0

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "tile_count": self.tile_count,
            "mean_mse": round(self.mean_mse, 6),
        }


@dataclass(frozen=True, slots=True)
class TileMSE:
    col: int
    row: int
    mse: float


@dataclass(frozen=True, slots=True)
class DiffResult:
    changed: bool
    dhash_hamming: int
    tiles: tuple[TileMSE, ...] = field(default_factory=tuple)
    regions: tuple[Region, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "changed": self.changed,
            "dhash_hamming": self.dhash_hamming,
            "tiles": [
                {"col": t.col, "row": t.row, "mse": round(t.mse, 6)}
                for t in self.tiles
            ],
            "regions": [r.to_dict() for r in self.regions],
        }


def dhash(frame: Any, hash_size: int = 8) -> int:
    """Difference hash: (hash_size+1) x hash_size luminance samples, horizontal diff."""
    gray = to_gray(frame)
    w, h = gray.width, gray.height
    cols, rows = hash_size + 1, hash_size
    data = gray.data
    samples = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        sy = min(h - 1, int((r + 0.5) * h / rows))
        row_off = sy * w
        for c in range(cols):
            sx = min(w - 1, int((c + 0.5) * w / cols))
            samples[r][c] = data[row_off + sx]
    bits = 0
    for r in range(rows):
        for c in range(hash_size):
            bits = (bits << 1) | (1 if samples[r][c] > samples[r][c + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _tile_bounds(width: int, height: int, cols: int, rows: int, col: int, row: int):
    x0 = col * width // cols
    x1 = (col + 1) * width // cols
    y0 = row * height // rows
    y1 = (row + 1) * height // rows
    return x0, y0, x1, y1


def grid_mse(
    prev: Any,
    curr: Any,
    *,
    cols: int = 16,
    rows: int = 9,
) -> list[TileMSE]:
    """Per-tile normalized MSE (0..1) between two grayscale frames."""
    a, b = to_gray(prev), to_gray(curr)
    if (a.width, a.height) != (b.width, b.height):
        raise ValueError(
            f"frame size mismatch: {(a.width, a.height)} vs {(b.width, b.height)}"
        )
    if cols <= 0 or rows <= 0:
        raise ValueError("cols/rows must be positive")
    out: list[TileMSE] = []
    denom = 255.0 * 255.0
    for row in range(rows):
        for col in range(cols):
            x0, y0, x1, y1 = _tile_bounds(a.width, a.height, cols, rows, col, row)
            total = 0
            count = 0
            for y in range(y0, y1):
                base = y * a.width
                for x in range(x0, x1):
                    d = a.data[base + x] - b.data[base + x]
                    total += d * d
                    count += 1
            mse = (total / count) / denom if count else 0.0
            out.append(TileMSE(col=col, row=row, mse=mse))
    return out


def _components(changed: set[tuple[int, int]], cols: int, rows: int) -> list[set[tuple[int, int]]]:
    seen: set[tuple[int, int]] = set()
    comps: list[set[tuple[int, int]]] = []
    for start in sorted(changed):
        if start in seen:
            continue
        comp: set[tuple[int, int]] = set()
        q: deque[tuple[int, int]] = deque([start])
        seen.add(start)
        while q:
            c, r = q.popleft()
            comp.add((c, r))
            for dc in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    if dc == 0 and dr == 0:
                        continue
                    nc, nr = c + dc, r + dr
                    if 0 <= nc < cols and 0 <= nr < rows and (nc, nr) in changed and (nc, nr) not in seen:
                        seen.add((nc, nr))
                        q.append((nc, nr))
        comps.append(comp)
    return comps


def _rect_gap(a: Region, b: Region) -> int:
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    dx = max(0, max(a.x, b.x) - min(ax2, bx2))
    dy = max(0, max(a.y, b.y) - min(ay2, by2))
    return max(dx, dy)


def _union(a: Region, b: Region) -> Region:
    x0 = min(a.x, b.x)
    y0 = min(a.y, b.y)
    x1 = max(a.x + a.w, b.x + b.w)
    y1 = max(a.y + a.h, b.y + b.h)
    tc = a.tile_count + b.tile_count
    mean = (
        (a.mean_mse * a.tile_count + b.mean_mse * b.tile_count) / tc if tc else 0.0
    )
    return Region(x0, y0, x1 - x0, y1 - y0, tile_count=tc, mean_mse=mean)


def _merge_regions(regions: list[Region], gap: int) -> list[Region]:
    merged = list(regions)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if _rect_gap(merged[i], merged[j]) <= gap:
                    merged[i] = _union(merged[i], merged[j])
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return merged


def diff_frames(
    prev: Any,
    curr: Any,
    *,
    cols: int = 16,
    rows: int = 9,
    mse_threshold: float = 0.004,
    dhash_skip_threshold: int = 0,
    min_area: int = 16,
    padding: int = 2,
    merge_gap: int = 2,
) -> DiffResult:
    """Compare two frames and return changed tiles + merged pixel regions."""
    a, b = to_gray(prev), to_gray(curr)
    if (a.width, a.height) != (b.width, b.height):
        raise ValueError(
            f"frame size mismatch: {(a.width, a.height)} vs {(b.width, b.height)}"
        )
    hd = hamming(dhash(a), dhash(b))
    if hd <= dhash_skip_threshold:
        return DiffResult(changed=False, dhash_hamming=hd)

    tiles = grid_mse(a, b, cols=cols, rows=rows)
    changed_tiles = [t for t in tiles if t.mse >= mse_threshold]
    if not changed_tiles:
        return DiffResult(changed=False, dhash_hamming=hd, tiles=())

    tile_map = {(t.col, t.row): t.mse for t in changed_tiles}
    comps = _components(set(tile_map), cols, rows)
    regions: list[Region] = []
    for comp in comps:
        min_x0 = min(_tile_bounds(a.width, a.height, cols, rows, c, r)[0] for c, r in comp)
        min_y0 = min(_tile_bounds(a.width, a.height, cols, rows, c, r)[1] for c, r in comp)
        max_x1 = max(_tile_bounds(a.width, a.height, cols, rows, c, r)[2] for c, r in comp)
        max_y1 = max(_tile_bounds(a.width, a.height, cols, rows, c, r)[3] for c, r in comp)
        x0 = max(0, min_x0 - padding)
        y0 = max(0, min_y0 - padding)
        x1 = min(a.width, max_x1 + padding)
        y1 = min(a.height, max_y1 + padding)
        if x1 <= x0 or y1 <= y0:
            continue
        region = Region(
            x=x0,
            y=y0,
            w=x1 - x0,
            h=y1 - y0,
            tile_count=len(comp),
            mean_mse=sum(tile_map[p] for p in comp) / len(comp),
        )
        if region.area >= min_area:
            regions.append(region)

    regions = _merge_regions(regions, merge_gap)
    regions.sort(key=lambda r: (r.y, r.x, r.w, r.h))
    return DiffResult(
        changed=bool(regions),
        dhash_hamming=hd,
        tiles=tuple(changed_tiles),
        regions=tuple(regions),
    )


class FrameMailbox:
    """Latest-frame-only mailbox with sequence numbers for 24fps producers."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq = 0
        self._frame: Any = None
        self._timestamp: float | None = None
        self._closed = False

    def publish(self, frame: Any, timestamp: float | None = None) -> int:
        with self._cond:
            self._seq += 1
            self._frame = frame
            self._timestamp = time.time() if timestamp is None else timestamp
            self._cond.notify_all()
            return self._seq

    def latest(self) -> tuple[int, Any] | None:
        with self._cond:
            if self._frame is None:
                return None
            return self._seq, self._frame

    @property
    def seq(self) -> int:
        with self._cond:
            return self._seq

    @property
    def timestamp(self) -> float | None:
        with self._cond:
            return self._timestamp

    def wait_for_new(self, after_seq: int = 0, timeout: float | None = None) -> tuple[int, Any] | None:
        """Block until a frame with seq > after_seq exists (drops intermediate frames)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._seq <= after_seq and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._frame is None:
                return None
            return self._seq, self._frame

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._frame = None
            self._timestamp = None
