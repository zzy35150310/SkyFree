"""Real-screen robustness augmentations for FIM inputs.

All ops work on uint8 numpy images and are deterministic given a
`numpy.random.RandomState`. Used by FIMDataset when `augment=True`.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

AUGMENT_OPS = ("brightness", "contrast", "blur", "jpeg", "scale", "occlude", "dpi")


@dataclass
class AugmentConfig:
    p_brightness: float = 0.5
    p_contrast: float = 0.5
    p_blur: float = 0.3
    p_jpeg: float = 0.4
    p_scale: float = 0.4
    p_occlude: float = 0.25
    p_dpi: float = 0.3
    strength: float = 1.0
    ops: Sequence[str] | None = None  # restrict to subset (for tests/ablation)


def _enabled(cfg: AugmentConfig, op: str, p: float, rng: np.random.RandomState) -> bool:
    if cfg.ops is not None:
        return op in cfg.ops
    return bool(rng.rand() < p)


def _to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(img, mode="RGB")


def _from_pil(im: Image.Image, shape: tuple[int, ...]) -> np.ndarray:
    if im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _brightness(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    factor = 1.0 + rng.uniform(-0.35, 0.35) * s
    return ImageEnhance.Brightness(im).enhance(factor)


def _contrast(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    factor = 1.0 + rng.uniform(-0.35, 0.35) * s
    return ImageEnhance.Contrast(im).enhance(factor)


def _blur(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    radius = float(rng.uniform(0.8, 2.0) * max(s, 0.1))
    return im.filter(ImageFilter.GaussianBlur(radius=radius))


def _jpeg(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    quality = int(np.clip(rng.randint(35, 91) / max(s, 0.1), 20, 95))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _scale(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    w, h = im.size
    factor = float(rng.uniform(1.0 - 0.25 * s, 1.0 + 0.25 * s))
    nw, nh = max(8, int(round(w * factor))), max(8, int(round(h * factor)))
    scaled = im.resize((nw, nh), Image.BILINEAR)
    if nw >= w and nh >= h:
        x0, y0 = (nw - w) // 2, (nh - h) // 2
        return scaled.crop((x0, y0, x0 + w, y0 + h))
    canvas = Image.new("RGB", (w, h), tuple(int(c) for c in np.asarray(im).reshape(-1, 3).mean(0)))
    canvas.paste(scaled, ((w - nw) // 2, (h - nh) // 2))
    return canvas


def _dpi(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    """Simulate DPI mismatch: resample to non-native scale and back with aliasing."""
    w, h = im.size
    factors = [0.5, 0.67, 0.75, 1.25, 1.5, 2.0]
    factor = float(rng.choice(factors))
    # blend between 1.0 and chosen factor by strength
    factor = 1.0 + (factor - 1.0) * min(max(s, 0.0), 1.5)
    nw, nh = max(4, int(round(w / factor))), max(4, int(round(h / factor)))
    small = im.resize((nw, nh), Image.BILINEAR)
    resample = Image.NEAREST if rng.rand() < 0.4 else Image.BILINEAR
    out = small.resize((w, h), resample)
    if rng.rand() < 0.5:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=2))
    return out


def _occlude(im: Image.Image, rng: np.random.RandomState, s: float) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32).copy()
    h, w = arr.shape[:2]
    frac_w = float(rng.uniform(0.08, 0.35) * min(max(s, 0.2), 1.5))
    frac_h = float(rng.uniform(0.08, 0.35) * min(max(s, 0.2), 1.5))
    rw, rh = max(4, int(w * frac_w)), max(4, int(h * frac_h))
    x0 = int(rng.randint(0, max(1, w - rw + 1)))
    y0 = int(rng.randint(0, max(1, h - rh + 1)))
    if rng.rand() < 0.5:
        color = np.array([rng.randint(0, 256) for _ in range(3)], dtype=np.float32)
        arr[y0:y0 + rh, x0:x0 + rw] = color
    else:
        # random noise block (e.g. tooltip/toolbar occlusion)
        arr[y0:y0 + rh, x0:x0 + rw] = rng.randint(0, 256, size=(rh, rw, 3)).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


_FRAME_OPS = {
    "brightness": _brightness,
    "contrast": _contrast,
    "blur": _blur,
    "jpeg": _jpeg,
    "scale": _scale,
    "occlude": _occlude,
    "dpi": _dpi,
}


def augment_frame(frame: np.ndarray, rng: np.random.RandomState,
                  config: AugmentConfig | None = None) -> np.ndarray:
    """Apply random robustness ops to an HxWx3 uint8 RGB frame."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB frame, got {frame.shape}")
    cfg = config or AugmentConfig()
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    im = _to_pil(frame)
    s = cfg.strength
    probs = {
        "brightness": cfg.p_brightness,
        "contrast": cfg.p_contrast,
        "blur": cfg.p_blur,
        "jpeg": cfg.p_jpeg,
        "scale": cfg.p_scale,
        "occlude": cfg.p_occlude,
        "dpi": cfg.p_dpi,
    }
    for op in AUGMENT_OPS:
        if _enabled(cfg, op, probs[op], rng):
            im = _FRAME_OPS[op](im, rng, s)
    return _from_pil(im, frame.shape)


def augment_temporal(seq: np.ndarray, rng: np.random.RandomState,
                     config: AugmentConfig | None = None) -> np.ndarray:
    """Apply photometric ops consistently across a (T, H, W) uint8 grayscale stack."""
    if seq.ndim != 3:
        raise ValueError(f"expected (T,H,W) temporal stack, got {seq.shape}")
    cfg = config or AugmentConfig()
    s = cfg.strength
    arr = seq.astype(np.float32)
    # global brightness/contrast consistent over the sequence
    if _enabled(cfg, "brightness", cfg.p_brightness, rng):
        arr = arr * (1.0 + rng.uniform(-0.35, 0.35) * s)
    if _enabled(cfg, "contrast", cfg.p_contrast, rng):
        mean = arr.mean()
        arr = (arr - mean) * (1.0 + rng.uniform(-0.35, 0.35) * s) + mean
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = np.empty_like(arr)
    do_blur = _enabled(cfg, "blur", cfg.p_blur, rng)
    do_jpeg = _enabled(cfg, "jpeg", cfg.p_jpeg, rng)
    do_dpi = _enabled(cfg, "dpi", cfg.p_dpi, rng)
    do_scale = _enabled(cfg, "scale", cfg.p_scale, rng)
    quality = int(rng.randint(40, 91))
    dpi_factor = float(rng.choice([0.5, 0.67, 1.5, 2.0]))
    scale_factor = float(rng.uniform(0.85, 1.15))
    for t in range(arr.shape[0]):
        im = Image.fromarray(arr[t], mode="L")
        if do_blur:
            im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.2) * s)))
        if do_jpeg:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            im = Image.open(buf).convert("L")
        if do_scale:
            w, h = im.size
            nw, nh = max(4, int(w * scale_factor)), max(4, int(h * scale_factor))
            im2 = im.resize((nw, nh), Image.BILINEAR)
            if nw >= w and nh >= h:
                im = im2.crop(((nw - w) // 2, (nh - h) // 2,
                               (nw - w) // 2 + w, (nh - h) // 2 + h))
            else:
                canvas = Image.new("L", (w, h), int(arr[t].mean()))
                canvas.paste(im2, ((w - nw) // 2, (h - nh) // 2))
                im = canvas
        if do_dpi:
            w, h = im.size
            nw, nh = max(4, int(w / dpi_factor)), max(4, int(h / dpi_factor))
            im = im.resize((nw, nh), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        out[t] = np.asarray(im, dtype=np.uint8)
    return out


def augment_sample(frame: np.ndarray, temporal: np.ndarray, rng: np.random.RandomState,
                   config: AugmentConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Augment current frame (HxWx3) and temporal stack (T,H,W) together."""
    cfg = config or AugmentConfig()
    # derive two independent streams so frame/temporal choices don't correlate
    seed = int(rng.randint(0, 2**31 - 1))
    rng_frame = np.random.RandomState(seed)
    rng_temp = np.random.RandomState((seed + 7919) % (2**31 - 1))
    return augment_frame(frame, rng_frame, cfg), augment_temporal(temporal, rng_temp, cfg)
