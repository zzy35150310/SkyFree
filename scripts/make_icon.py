#!/usr/bin/env python3
"""Generate the SkyFree app icon (.png + .icns) with Pillow.

Design: macOS-style rounded square, sky gradient (cyan -> blue -> violet),
glassy highlight, white paper-plane wing + small cursor spark.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "apps" / "macos" / "Resources"
ICONSET = RES_DIR / "AppIcon.iconset"
SIZE = 1024
SS = 2  # supersampling


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def _gradient(size: int) -> Image.Image:
    top = (86, 214, 255)      # sky cyan
    mid = (58, 130, 246)      # blue
    bottom = (124, 92, 255)   # violet
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        t = y / (size - 1)
        color = _lerp(top, mid, t * 2) if t < 0.5 else _lerp(mid, bottom, (t - 0.5) * 2)
        for x in range(size):
            px[x, y] = color
    return img


def _rounded_mask(size: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return mask


def render(size: int = SIZE) -> Image.Image:
    s = size * SS
    base = _gradient(s).convert("RGBA")

    # Soft radial glow top-left
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([-s * 0.35, -s * 0.45, s * 0.75, s * 0.55], fill=(255, 255, 255, 90))
    glow = glow.filter(ImageFilter.GaussianBlur(s * 0.12))
    base = Image.alpha_composite(base, glow)

    draw = ImageDraw.Draw(base)

    # Paper-plane wing (stylized "free sky" flight), white with soft shadow
    cx, cy = s * 0.5, s * 0.52
    p_nose = (s * 0.80, s * 0.26)
    p_left = (s * 0.20, s * 0.46)
    p_fold = (s * 0.50, s * 0.60)
    p_tail = (s * 0.40, s * 0.82)
    p_wing = (s * 0.62, s * 0.66)

    shadow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    off = s * 0.025
    plane = [p_nose, p_left, p_fold, p_tail, p_wing]
    sd.polygon([(x, y + off) for x, y in plane], fill=(10, 30, 90, 120))
    shadow = shadow.filter(ImageFilter.GaussianBlur(s * 0.03))
    base = Image.alpha_composite(base, shadow)
    draw = ImageDraw.Draw(base)

    draw.polygon(plane, fill=(255, 255, 255, 245))
    # fold shading
    draw.polygon([p_fold, p_nose, p_wing], fill=(214, 236, 255, 255))
    draw.line([p_left, p_fold, p_nose], fill=(255, 255, 255, 255), width=int(s * 0.012), joint="curve")

    # Cursor spark (small rounded pointer) bottom-right of the plane
    kx, ky = s * 0.70, s * 0.66
    k = s * 0.10
    cursor = [
        (kx, ky),
        (kx, ky + k * 1.55),
        (kx + k * 0.42, ky + k * 1.18),
        (kx + k * 0.72, ky + k * 1.80),
        (kx + k * 0.98, ky + k * 1.66),
        (kx + k * 0.68, ky + k * 1.05),
        (kx + k * 1.20, ky + k * 1.02),
    ]
    csh = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(csh).polygon([(x + s * 0.012, y + s * 0.016) for x, y in cursor], fill=(10, 20, 70, 120))
    csh = csh.filter(ImageFilter.GaussianBlur(s * 0.018))
    base = Image.alpha_composite(base, csh)
    draw = ImageDraw.Draw(base)
    draw.polygon(cursor, fill=(255, 255, 255, 250))
    draw.line(cursor + [cursor[0]], fill=(120, 190, 255, 255), width=int(s * 0.010), joint="curve")

    # Glass rim highlight
    rim = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rim)
    rd.rounded_rectangle([s * 0.02, s * 0.02, s * 0.98, s * 0.98], radius=int(s * 0.22),
                         outline=(255, 255, 255, 110), width=int(s * 0.012))
    base = Image.alpha_composite(base, rim)

    # macOS squircle mask
    mask = _rounded_mask(s, int(s * 0.225))
    base.putalpha(mask)
    return base.resize((size, size), Image.LANCZOS)


def main() -> int:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    master = render(SIZE)
    png_path = RES_DIR / "AppIcon.png"
    master.save(png_path)

    if ICONSET.exists():
        shutil.rmtree(ICONSET)
    ICONSET.mkdir(parents=True)
    sizes = {
        "icon_16x16.png": 16, "icon_16x16@2x.png": 32,
        "icon_32x32.png": 32, "icon_32x32@2x.png": 64,
        "icon_128x128.png": 128, "icon_128x128@2x.png": 256,
        "icon_256x256.png": 256, "icon_256x256@2x.png": 512,
        "icon_512x512.png": 512, "icon_512x512@2x.png": 1024,
    }
    for name, px in sizes.items():
        master.resize((px, px), Image.LANCZOS).save(ICONSET / name)
    icns_path = RES_DIR / "AppIcon.icns"
    subprocess.run(["iconutil", "-c", "icns", str(ICONSET), "-o", str(icns_path)], check=True)
    shutil.rmtree(ICONSET)
    print(f"icon: {png_path}")
    print(f"icns: {icns_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
