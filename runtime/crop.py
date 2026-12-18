"""Changed-region cropping and a persistent scene canvas.

The scene canvas only patches the regions reported by runtime.diff, keeping a
full-resolution composite without re-copying the whole frame each tick.
Pillow is used when available; otherwise a minimal RGB byte canvas is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .diff import GrayFrame, Region, to_gray


@dataclass(frozen=True)
class CropPatch:
    region: Region
    image: Any  # PIL.Image.Image
    rgb_bytes: bytes | None = None

    def to_png(self) -> bytes:
        import io

        buf = io.BytesIO()
        self.image.save(buf, format="PNG")
        return buf.getvalue()

    def to_jpeg(self, quality: int = 80) -> bytes:
        import io

        buf = io.BytesIO()
        self.image.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def _to_pil(frame: Any):
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, GrayFrame):
        return frame.to_pil().convert("RGB")
    if isinstance(frame, tuple) and len(frame) == 3:
        w, h, data = frame
        return GrayFrame(int(w), int(h), bytes(data)).to_pil().convert("RGB")
    if hasattr(frame, "convert") and hasattr(frame, "size"):
        return frame.convert("RGB")
    raise TypeError(f"unsupported frame type: {type(frame)!r}")


def crop_regions(
    frame: Any,
    regions: Iterable[Region],
    *,
    padding: int = 0,
    min_size: int = 1,
) -> list[CropPatch]:
    """Crop each region (clipped to frame bounds) from frame."""
    img = _to_pil(frame)
    fw, fh = img.size
    patches: list[CropPatch] = []
    for region in regions:
        x0 = max(0, region.x - padding)
        y0 = max(0, region.y - padding)
        x1 = min(fw, region.x + region.w + padding)
        y1 = min(fh, region.y + region.h + padding)
        if x1 - x0 < min_size or y1 - y0 < min_size:
            continue
        cropped = img.crop((x0, y0, x1, y1))
        actual = Region(
            x=x0,
            y=y0,
            w=x1 - x0,
            h=y1 - y0,
            tile_count=region.tile_count,
            mean_mse=region.mean_mse,
        )
        patches.append(CropPatch(region=actual, image=cropped, rgb_bytes=cropped.tobytes()))
    return patches


class SceneCanvas:
    """Persistent full-frame canvas updated only on changed regions."""

    def __init__(self, width: int, height: int, background: tuple[int, int, int] = (0, 0, 0)):
        from PIL import Image

        if width <= 0 or height <= 0:
            raise ValueError("canvas dimensions must be positive")
        self.width = width
        self.height = height
        self.image = Image.new("RGB", (width, height), background)
        self.patch_count = 0
        self.updated_pixels = 0

    def update(self, frame: Any, regions: Iterable[Region]) -> list[CropPatch]:
        """Patch only the changed regions into the canvas and return patches."""
        src = _to_pil(frame)
        if src.size != (self.width, self.height):
            raise ValueError(
                f"frame size {src.size} != canvas {(self.width, self.height)}"
            )
        patches = crop_regions(src, regions)
        for patch in patches:
            r = patch.region
            self.image.paste(patch.image, (r.x, r.y))
            self.updated_pixels += r.w * r.h
        self.patch_count += len(patches)
        return patches

    def crop(self, region: Region) -> CropPatch | None:
        patches = crop_regions(self.image, [region], min_size=1)
        return patches[0] if patches else None

    def snapshot(self):
        return self.image.copy()

    def gray(self) -> GrayFrame:
        return to_gray(self.image)
