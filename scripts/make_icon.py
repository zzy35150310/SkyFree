#!/usr/bin/env python3
"""Generate the SkyFree app icon (.png + .icns) with Pillow.

Design: macOS-style rounded square with a deep night-sky gradient and the
Doubao-style simulated pointer — a paper-plane arrow whose three corners are
all rounded, fading from vivid blue at the tip to white at the tail.
The outline points are the same traced design-grid points used by the
ThunderCore virtual cursor (`DoubaoCursorShape` in Overlay.swift).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "apps" / "macos" / "Resources"
ICONSET = RES_DIR / "AppIcon.iconset"
SIZE = 1024
SS = 2  # supersampling

# --- Doubao-style pointer geometry (256x256 design grid, y down) -----------
DESIGN_HEIGHT = 136.3
OUTLINE = [
    (75.17, 61.00), (79.00, 60.79), (83.00, 61.74),
    (191.00, 111.71), (195.48, 115.00), (198.26, 119.00),
    (199.42, 123.00), (199.30, 128.00), (197.12, 133.00),
    (193.00, 137.14), (188.00, 139.31), (155.00, 147.69),
    (151.00, 149.66), (147.00, 153.04), (143.62, 158.00),
    (131.25, 190.00), (127.74, 194.00), (124.00, 196.28),
    (119.00, 197.08), (114.00, 196.08), (109.45, 193.00),
    (106.55, 189.00), (64.72, 81.00), (63.56, 74.00),
    (64.79, 69.00), (69.00, 63.66),
]

CURSOR_BLUE = (36, 128, 252)     # #2480FC at the tip
CURSOR_WHITE = (245, 248, 253)   # #F5F8FD at the tail


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def _gradient(size: int) -> Image.Image:
    top = (9, 24, 74)        # deep night sky
    mid = (18, 50, 148)      # cobalt
    bottom = (30, 84, 214)   # sky blue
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


def _catmull_rom_closed(points, steps: int = 24, alpha: float = 0.5):
    """Sample the closed centripetal Catmull-Rom spline (alpha = 0.5) used by
    Overlay.swift's `DoubaoCursorShape.smoothClosedPath` (Barry-Goldman form).
    Centripetal spacing keeps tight rounded corners free of overshoot loops."""
    n = len(points)
    out = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]

        def knot(a, b, t):
            return t + max(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5, 1e-6) ** alpha

        t0 = 0.0
        t1 = knot(p0, p1, t0)
        t2 = knot(p1, p2, t1)
        t3 = knot(p2, p3, t2)
        for j in range(steps):
            t = t1 + (t2 - t1) * j / steps

            def mix(a, b, ta, tb):
                w = (t - ta) / (tb - ta)
                return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)

            a1 = mix(p0, p1, t0, t1)
            a2 = mix(p1, p2, t1, t2)
            a3 = mix(p2, p3, t2, t3)
            b1 = mix(a1, a2, t0, t2)
            b2 = mix(a2, a3, t1, t3)
            out.append(mix(b1, b2, t1, t2))
    return out


def _cursor_layout(size: int, height_ratio: float = 0.633):
    """Maps design-grid points to canvas pixels, centred on the canvas."""
    xs = [p[0] for p in OUTLINE]
    ys = [p[1] for p in OUTLINE]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    scale = (size * height_ratio) / DESIGN_HEIGHT
    ox, oy = size / 2.0, size / 2.0

    def to_canvas(pt):
        return (ox + (pt[0] - cx) * scale, oy + (pt[1] - cy) * scale)

    return to_canvas, oy, cy, scale


def render(size: int = SIZE) -> Image.Image:
    s = size * SS
    base = _gradient(s).convert("RGBA")

    # Soft sky glow from the top-left corner.
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([-s * 0.35, -s * 0.45, s * 0.75, s * 0.55], fill=(120, 200, 255, 70))
    glow = glow.filter(ImageFilter.GaussianBlur(s * 0.12))
    base = Image.alpha_composite(base, glow)

    to_canvas, oy, cy, scale = _cursor_layout(s)
    dense = [to_canvas(p) for p in _catmull_rom_closed(OUTLINE)]

    # Pointer silhouette mask.
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).polygon(dense, fill=255)

    # 1. Soft blue halo behind the pointer.
    halo = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    hd = ImageDraw.Draw(halo)
    hx, hy = to_canvas((131.5, 128.9))
    hr = s * 0.30
    hd.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(70, 150, 255, 110))
    halo = halo.filter(ImageFilter.GaussianBlur(s * 0.075))
    base = Image.alpha_composite(base, halo)

    # 2. Drop shadow under the pointer.
    shadow_alpha = mask.filter(ImageFilter.GaussianBlur(s * 0.022))
    shadow_alpha = shadow_alpha.point(lambda v: int(v * 0.55))
    shadow = Image.new("RGBA", (s, s), (4, 10, 32, 0))
    shadow.putalpha(shadow_alpha)
    shifted = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    shifted.paste(shadow, (0, int(s * 0.022)), shadow)
    base = Image.alpha_composite(base, shifted)

    # 3. Blue -> white gradient fill, following the design grid's vertical fade
    #    (blue reaches full strength ~15% down the shape, white by ~95%).
    grad = Image.new("RGBA", (s, s))
    gpx = grad.load()
    y_top = to_canvas((131.5, 82.0))[1]
    y_bottom = to_canvas((131.5, 190.0))[1]
    for y in range(s):
        t = (y - y_top) / max(y_bottom - y_top, 1e-6)
        t = max(0.0, min(1.0, t))
        color = _lerp(CURSOR_BLUE, CURSOR_WHITE, t) + (255,)
        for x in range(s):
            gpx[x, y] = color
    base.paste(grad, (0, 0), mask)

    # 4. Glassy inner rim highlight along the silhouette (inset band, so the
    #    rounded corners stay crisp without line-join spikes).
    band = max(3, int(s * 0.0085))
    if band % 2 == 0:
        band += 1
    eroded = mask.filter(ImageFilter.MinFilter(band))
    rim = ImageChops.subtract(mask, eroded)
    rim_layer = Image.new("RGBA", (s, s), (255, 255, 255, 0))
    rim_layer.putalpha(rim.point(lambda v: int(v * 0.55)))
    base = Image.alpha_composite(base, rim_layer)

    # Glass rim on the rounded-square edge.
    edge = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ed = ImageDraw.Draw(edge)
    ed.rounded_rectangle([s * 0.02, s * 0.02, s * 0.98, s * 0.98], radius=int(s * 0.205),
                         outline=(190, 225, 255, 70), width=int(s * 0.010))
    base = Image.alpha_composite(base, edge)

    # macOS squircle mask.
    squircle = _rounded_mask(s, int(s * 0.225))
    base.putalpha(squircle)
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