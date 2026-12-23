"""Synthetic UI frame dataset generator for the Frame Intent Model (FIM).

Each sample mimics one 24fps "change crop":
  - current frame crop: 128x128 RGB PNG
  - 8 previous frames: 64x64 grayscale stack (.npy)
  - AX summary feature vector (48 dims)
  - labels: change_type / component / intent

Run directly:
    python training/synth.py --out training/data/synth --n-train 800 --n-val 200 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHANGE_TYPES = [
    "none", "appear", "disappear", "text_change",
    "focus", "modal", "loading", "scroll", "selection",
]
COMPONENTS = [
    "button", "textfield", "searchbox", "menu",
    "item", "link", "dialog", "canvas", "unknown",
]
INTENTS = [
    "idle", "type", "click", "scroll",
    "wait", "confirm", "dismiss", "navigate",
]

CHANGE_TO_IDX = {k: i for i, k in enumerate(CHANGE_TYPES)}
COMPONENT_TO_IDX = {k: i for i, k in enumerate(COMPONENTS)}
INTENT_TO_IDX = {k: i for i, k in enumerate(INTENTS)}

IMAGE_SIZE = 128
SEQ_LEN = 8
SEQ_SIZE = 64
AX_DIM = 48
FULL_W, FULL_H = 256, 192

_CJK_FONT_PATHS = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

_FONT_CACHE: dict[tuple[bool, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def cjk_font_path() -> str | None:
    for p in _CJK_FONT_PATHS:
        if os.path.exists(p):
            return p
    return None


def _has_cjk_font() -> bool:
    return cjk_font_path() is not None


def _get_font(chinese: bool, size: int = 12):
    key = (chinese, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    font = None
    if chinese:
        for p in _CJK_FONT_PATHS:
            if os.path.exists(p):
                try:
                    font = ImageFont.truetype(p, size)
                    break
                except Exception:
                    continue
    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:  # very old Pillow
            font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


# ---------------------------------------------------------------------------
# AX summary features (48 dims). Layout is shared with the runtime feature
# extractor; keep in sync with docs/fim.md.
# ---------------------------------------------------------------------------
AX_LAYOUT = {
    "component_present": (0, 9),      # one-hot presence per COMPONENTS
    "component_count": (9, 9),        # count / 4
    "focused": (18, 1),
    "focused_is_text": (19, 1),
    "text_len": (20, 1),              # / 64
    "text_changed": (21, 1),
    "modal_present": (22, 1),
    "loading_present": (23, 1),
    "scroll_offset": (24, 1),         # / 200
    "selection_present": (25, 1),
    "cursor_in_crop": (26, 1),
    "cursor_x": (27, 1),              # 0..1 inside crop
    "cursor_y": (28, 1),              # 0..1 inside crop
    "n_nodes": (29, 1),               # / 32
    "backdrop_dim": (30, 1),
    "focus_ring": (31, 1),
    "anim_phase": (32, 1),
    "search_len": (33, 1),            # / 64
    "menu_open": (34, 1),
    "time_since_action": (35, 1),     # / 1000
    "click_count": (36, 1),           # / 4
}


def empty_ax() -> dict[str, Any]:
    return {
        "components": [],         # list of component names visible in full frame
        "focused": None,          # component kind focused, or None
        "text": "",
        "text_changed": False,
        "modal_present": False,
        "loading_present": False,
        "scroll_offset": 0.0,
        "selection_present": False,
        "cursor": (0.0, 0.0),     # full-frame pixel coords
        "n_nodes": 0,
        "backdrop_dim": False,
        "focus_ring": False,
        "anim_phase": 0.0,
        "search_text": "",
        "menu_open": False,
        "time_since_action": 0.0,
        "click_count": 0,
        "crop_box": (0, 0, IMAGE_SIZE, IMAGE_SIZE),
    }


def ax_to_features(ax: dict[str, Any]) -> np.ndarray:
    vec = np.zeros(AX_DIM, dtype=np.float32)
    comps = ax.get("components", [])
    for c in comps:
        if c in COMPONENT_TO_IDX:
            vec[0 + COMPONENT_TO_IDX[c]] = 1.0
    counts: dict[str, int] = {}
    for c in comps:
        counts[c] = counts.get(c, 0) + 1
    for c, n in counts.items():
        if c in COMPONENT_TO_IDX:
            vec[9 + COMPONENT_TO_IDX[c]] = min(n, 8) / 4.0
    focused = ax.get("focused")
    vec[18] = 1.0 if focused else 0.0
    vec[19] = 1.0 if focused in ("textfield", "searchbox") else 0.0
    vec[20] = min(len(ax.get("text", "")), 64) / 64.0
    vec[21] = 1.0 if ax.get("text_changed") else 0.0
    vec[22] = 1.0 if ax.get("modal_present") else 0.0
    vec[23] = 1.0 if ax.get("loading_present") else 0.0
    vec[24] = min(max(ax.get("scroll_offset", 0.0), 0.0), 200.0) / 200.0
    vec[25] = 1.0 if ax.get("selection_present") else 0.0
    cx, cy = ax.get("cursor", (0.0, 0.0))
    x0, y0, x1, y1 = ax.get("crop_box", (0, 0, IMAGE_SIZE, IMAGE_SIZE))
    cw, ch = max(x1 - x0, 1), max(y1 - y0, 1)
    inside = x0 <= cx <= x1 and y0 <= cy <= y1
    vec[26] = 1.0 if inside else 0.0
    vec[27] = min(max((cx - x0) / cw, 0.0), 1.0)
    vec[28] = min(max((cy - y0) / ch, 0.0), 1.0)
    vec[29] = min(ax.get("n_nodes", 0), 32) / 32.0
    vec[30] = 1.0 if ax.get("backdrop_dim") else 0.0
    vec[31] = 1.0 if ax.get("focus_ring") else 0.0
    vec[32] = float(ax.get("anim_phase", 0.0)) % 1.0
    vec[33] = min(len(ax.get("search_text", "")), 64) / 64.0
    vec[34] = 1.0 if ax.get("menu_open") else 0.0
    vec[35] = min(ax.get("time_since_action", 0.0), 1000.0) / 1000.0
    vec[36] = min(ax.get("click_count", 0), 4) / 4.0
    return vec


# ---------------------------------------------------------------------------
# Scene rendering
# ---------------------------------------------------------------------------
def _rand_color(rng: random.Random, lo: int, hi: int) -> tuple[int, int, int]:
    return tuple(rng.randint(lo, hi) for _ in range(3))  # type: ignore[return-value]


def _new_scene(rng: random.Random) -> dict[str, Any]:
    dark = rng.random() < 0.25
    bg = _rand_color(rng, 20, 55) if dark else _rand_color(rng, 225, 248)
    accent = _rand_color(rng, 30, 200)
    scene = {
        "bg": bg,
        "dark": dark,
        "accent": accent,
        "widgets": [],
        "spinner": None,  # (cx, cy, radius, phase)
        "dim": False,
    }
    return scene


def _text_colors(scene: dict[str, Any]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if scene["dark"]:
        return (235, 235, 235), (45, 52, 68)
    return (30, 30, 30), (255, 255, 255)


def _draw_text(draw: ImageDraw.ImageDraw, xy, text: str, font, fill):
    draw.text(xy, text, font=font, fill=fill)


def _c(v) -> tuple[int, ...]:
    return tuple(int(x) for x in v)


_BG_POOL_CACHE: dict[str, list[Image.Image]] = {}


def load_real_backgrounds(dir_path: str | Path | None, max_n: int = 80) -> list[Image.Image]:
    """Load real desktop screenshots as composite backgrounds (downscaled to width 480, cached)."""
    if not dir_path:
        return []
    root = Path(dir_path).expanduser()
    key = str(root.resolve()) + f"|{max_n}"
    if key in _BG_POOL_CACHE:
        return _BG_POOL_CACHE[key]
    pool: list[Image.Image] = []
    if root.is_dir():
        files = sorted(p for p in root.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if files:
            step = max(1, len(files) // max_n)
            for fp in files[::step][:max_n]:
                try:
                    im = Image.open(fp).convert("RGB")
                    w, h = im.size
                    if w > 480:
                        im = im.resize((480, max(1, int(round(h * 480.0 / w)))), Image.BILINEAR)
                    pool.append(im)
                except Exception:
                    continue
    _BG_POOL_CACHE[key] = pool
    return pool


def _sample_background(pool: list[Image.Image], seed: int) -> Image.Image:
    """Deterministically pick a sub-crop of a real screenshot sized to the 4:3 synth canvas."""
    brng = random.Random(seed * 7919 + 17)
    base = pool[brng.randrange(len(pool))]
    w0, h0 = base.size
    aspect = FULL_W / float(FULL_H)
    frac = brng.uniform(0.55, 1.0)
    cw = max(64, int(w0 * frac))
    ch = max(48, int(round(cw / aspect)))
    if ch > h0:
        ch = h0
        cw = min(w0, max(64, int(round(ch * aspect))))
    x0 = brng.randint(0, max(0, w0 - cw))
    y0 = brng.randint(0, max(0, h0 - ch))
    bg = base.crop((x0, y0, x0 + cw, y0 + ch))
    if brng.random() < 0.5:
        bg = bg.transpose(Image.FLIP_LEFT_RIGHT)
    try:
        from PIL import ImageEnhance
        bg = ImageEnhance.Brightness(bg).enhance(brng.uniform(0.86, 1.12))
        bg = ImageEnhance.Contrast(bg).enhance(brng.uniform(0.88, 1.12))
    except Exception:
        pass
    return bg


def _render_scene(scene: dict[str, Any], chinese: bool = False,
                  bg_image: Image.Image | None = None) -> Image.Image:
    if bg_image is not None:
        img = bg_image.convert("RGB").resize((FULL_W, FULL_H), Image.BILINEAR).copy()
    else:
        img = Image.new("RGB", (FULL_W, FULL_H), _c(scene["bg"]))
    draw = ImageDraw.Draw(img)
    fg, panel_fg = _text_colors(scene)
    font = _get_font(chinese, 11)
    small = _get_font(chinese, 9)
    accent = _c(scene["accent"])

    for w in scene["widgets"]:
        kind = w["kind"]
        x0, y0, x1, y1 = w["rect"]
        state = w.get("state", {})
        if kind == "canvas":
            fill = (250, 250, 252) if not scene["dark"] else (36, 40, 52)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=fill,
                                   outline=(150, 150, 165), width=1)
            content = w.get("content", [])
            scroll = int(state.get("scroll", 0))
            inner = draw
            clip_top, clip_bot = y0 + 4, y1 - 4
            for i, row in enumerate(content):
                ry = y0 + 10 + i * 18 - scroll
                if ry < clip_top - 10 or ry > clip_bot:
                    continue
                rw = x1 - x0 - 24
                shade = 190 + (i * 13) % 45
                inner.rounded_rectangle((x0 + 10, ry, x0 + 10 + rw, ry + 10),
                                        radius=3,
                                        fill=(shade, shade, min(255, shade + 10)))
                if row.get("text"):
                    _draw_text(draw, (x0 + 14, ry - 2), row["text"], small, fg)
            if w.get("new_panel"):
                draw.rounded_rectangle((x0 + 12, y0 + 12, x1 - 12, y1 - 12),
                                       radius=4, fill=accent, outline=(255, 255, 255))
                _draw_text(draw, (x0 + 22, y0 + 24), w["new_panel"], font, (255, 255, 255))
        elif kind == "button":
            fill = _c(w.get("color", accent))
            if state.get("pressed"):
                fill = tuple(max(0, c - 50) for c in fill)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=fill,
                                   outline=(60, 60, 70), width=1)
            _draw_text(draw, (x0 + 12, y0 + (y1 - y0) // 2 - 7), w.get("text", "OK"),
                       font, (255, 255, 255))
            if state.get("focus"):
                draw.rounded_rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), radius=10,
                                       outline=(60, 140, 255), width=2)
        elif kind in ("textfield", "searchbox"):
            fill = (255, 255, 255) if not scene["dark"] else (28, 32, 42)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=fill,
                                   outline=(120, 120, 135), width=1)
            tx = x0 + 8
            if kind == "searchbox":
                cx, cy = x0 + 13, (y0 + y1) // 2
                draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline=(110, 110, 125), width=1)
                draw.line((cx + 3, cy + 3, cx + 7, cy + 7), fill=(110, 110, 125), width=1)
                tx = x0 + 24
            txt = state.get("text", "")
            _draw_text(draw, (tx, (y0 + y1) // 2 - 7), txt, font, fg)
            if state.get("focus"):
                draw.rounded_rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), radius=6,
                                       outline=(60, 140, 255), width=2)
        elif kind == "menu":
            fill = (255, 255, 255) if not scene["dark"] else (30, 34, 44)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=fill,
                                   outline=(130, 130, 145), width=1)
            rows = w.get("rows", [])
            scroll = int(state.get("scroll", 0))
            sel = state.get("selected")
            row_h = 18
            for i, row_text in enumerate(rows):
                ry = y0 + 5 + i * row_h - scroll
                if ry < y0 or ry + row_h > y1 + 2:
                    continue
                if sel == i:
                    draw.rectangle((x0 + 3, ry, x1 - 3, ry + row_h - 2), fill=(70, 130, 240))
                _draw_text(draw, (x0 + 10, ry + 2), row_text, small,
                           (255, 255, 255) if sel == i else fg)
        elif kind == "item":
            sel = state.get("selected")
            fill = (70, 130, 240) if sel else ((42, 46, 58) if scene["dark"] else (248, 248, 250))
            draw.rounded_rectangle((x0, y0, x1, y1), radius=4, fill=fill,
                                   outline=(150, 150, 165), width=1)
            icon = _c(w.get("color", accent))
            draw.rectangle((x0 + 5, y0 + 4, x0 + 17, y1 - 4), fill=icon)
            _draw_text(draw, (x0 + 24, (y0 + y1) // 2 - 6), w.get("text", "item"), small,
                       (255, 255, 255) if sel else fg)
        elif kind == "link":
            col = (60, 120, 230) if not scene["dark"] else (120, 170, 255)
            tw = draw.textlength(w.get("text", "link"), font=font)
            if state.get("selected"):
                draw.rounded_rectangle((x0 - 3, y0 - 2, x0 + tw + 4, y1 + 1), radius=3,
                                       fill=(70, 130, 240))
                col = (255, 255, 255)
            _draw_text(draw, (x0, y0), w.get("text", "link"), font, col)
            draw.line((x0, y1 - 1, x0 + tw, y1 - 1), fill=col, width=1)
            if state.get("focus"):
                draw.rounded_rectangle((x0 - 4, y0 - 3, x0 + tw + 4, y1 + 2), radius=3,
                                       outline=(60, 140, 255), width=2)
        elif kind == "dialog":
            draw.rectangle((x0, y0, x1, y1), fill=(250, 250, 252),
                           outline=(90, 90, 110), width=2)
            draw.rectangle((x0, y0, x1, y0 + 20), fill=(70, 110, 200))
            _draw_text(draw, (x0 + 8, y0 + 4), w.get("title", "Dialog"), font, (255, 255, 255))
            _draw_text(draw, (x0 + 10, y0 + 30), w.get("body", "Are you sure?"), small,
                       (30, 30, 30))
            bx = x0 + 12
            for label in w.get("buttons", ["OK", "Cancel"]):
                bw = max(40, int(draw.textlength(label, font=small)) + 16)
                by = y1 - 24
                draw.rounded_rectangle((bx, by, bx + bw, by + 18), radius=4,
                                       fill=(70, 130, 240))
                _draw_text(draw, (bx + 6, by + 3), label, small, (255, 255, 255))
                bx += bw + 8
    if scene.get("dim"):
        overlay = Image.new("RGBA", (FULL_W, FULL_H), (0, 0, 0, 110))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(img)
    sp = scene.get("spinner")
    if sp is not None:
        cx, cy, r, phase = sp
        for k in range(3):
            start = (phase * 360 + k * 120) % 360
            draw.arc((cx - r, cy - r, cx + r, cy + r), start=start, end=start + 80,
                     fill=accent, width=3)
    return img


# ---------------------------------------------------------------------------
# Scenario templates
# ---------------------------------------------------------------------------
def _clamp_rect(rng: random.Random, w: int, h: int, margin: int = 14) -> tuple[int, int, int, int]:
    x0 = rng.randint(margin, FULL_W - margin - w)
    y0 = rng.randint(margin, FULL_H - margin - h)
    return (x0, y0, x0 + w, y0 + h)


def _add_distractors(scene: dict[str, Any], rng: random.Random, chinese: bool, n: int = 2):
    fg, _ = _text_colors(scene)
    for _ in range(n):
        kind = rng.choice(["button", "item", "link", "canvas"])
        if kind == "button":
            rect = _clamp_rect(rng, rng.randint(48, 80), rng.randint(22, 30))
            scene["widgets"].append({"kind": "button", "rect": rect,
                                     "text": _txt(rng, "Btn", "按钮", chinese),
                                     "color": _rand_color(rng, 60, 180)})
        elif kind == "item":
            rect = _clamp_rect(rng, rng.randint(70, 110), rng.randint(24, 30))
            scene["widgets"].append({"kind": "item", "rect": rect,
                                     "text": _txt(rng, "Row", "项目", chinese),
                                     "color": _rand_color(rng, 60, 180)})
        elif kind == "link":
            rect = _clamp_rect(rng, 60, 18)
            scene["widgets"].append({"kind": "link", "rect": rect,
                                     "text": _txt(rng, "Link", "链接", chinese)})
        else:
            rect = _clamp_rect(rng, rng.randint(80, 120), rng.randint(50, 80))
            scene["widgets"].append({"kind": "canvas", "rect": rect,
                                     "content": [{"text": ""} for _ in range(3)]})


def _txt(rng: random.Random, en: str, zh: str, chinese: bool) -> str:
    return zh if (chinese and _has_cjk_font()) else en


def _base(rng: random.Random, chinese: bool, distractors: int = 2) -> dict[str, Any]:
    scene = _new_scene(rng)
    _add_distractors(scene, rng, chinese, n=distractors)
    return scene


def _copy_scene(scene: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(scene))


def _build_sample(rng: random.Random, scenario: str, chinese: bool,
                 bg_image: Image.Image | None = None) -> dict[str, Any]:
    """Return {frames: [9 PIL images], after_ax: dict, crop_center: (x,y), meta}."""
    frames: list[Image.Image] = []
    ax = empty_ax()
    after_scene: dict[str, Any]
    before_scene: dict[str, Any]
    target_rect = (80, 60, 176, 100)

    def finish(before, after, target, before_ax, after_ax, n_anim=0):
        after_scene_local = after
        x0, y0, x1, y1 = target
        cx = min(max((x0 + x1) // 2, IMAGE_SIZE // 2), FULL_W - IMAGE_SIZE // 2)
        cy = min(max((y0 + y1) // 2, IMAGE_SIZE // 2), FULL_H - IMAGE_SIZE // 2)
        cx += rng.randint(-6, 6)
        cy += rng.randint(-6, 6)
        cx = min(max(cx, IMAGE_SIZE // 2), FULL_W - IMAGE_SIZE // 2)
        cy = min(max(cy, IMAGE_SIZE // 2), FULL_H - IMAGE_SIZE // 2)
        box = (cx - IMAGE_SIZE // 2, cy - IMAGE_SIZE // 2,
               cx + IMAGE_SIZE // 2, cy + IMAGE_SIZE // 2)
        after_ax["crop_box"] = box
        after_ax["components"] = [w["kind"] for w in after_scene_local["widgets"]]
        after_ax["n_nodes"] = len(after_scene_local["widgets"]) * 3 + 2
        out_frames = []
        for t in range(SEQ_LEN):
            sc = _copy_scene(before)
            if n_anim and sc.get("spinner") is not None:
                sp = list(sc["spinner"])
                sp[3] = t / SEQ_LEN
                sc["spinner"] = tuple(sp)
                after_scene_local_anim = _copy_scene(after)
                if after_scene_local_anim.get("spinner") is not None:
                    sp2 = list(after_scene_local_anim["spinner"])
                    sp2[3] = t / SEQ_LEN
                    after_scene_local_anim["spinner"] = tuple(sp2)
                out_frames.append(_render_scene(sc, chinese, bg_image))
                if t == SEQ_LEN - 1:
                    out_frames[-1] = _render_scene(after_scene_local_anim, chinese, bg_image)
                continue
            out_frames.append(_render_scene(sc, chinese, bg_image))
        out_frames.append(_render_scene(after, chinese, bg_image))
        return {"frames": out_frames, "after_ax": after_ax, "box": box,
                "before_ax": before_ax}

    if scenario == "idle_unknown":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 40, 24)
        scene["widgets"].append({"kind": "canvas", "rect": _clamp_rect(rng, 90, 60),
                                 "content": [{"text": ""} for _ in range(2)]})
        ax["focused"] = None
        ax["cursor"] = (float(rect[0]), float(rect[1]))
        before_scene = after_scene = scene
        target_rect = rect
        return _make_labels(finish(before_scene, after_scene, target_rect, ax, _copy_ax(ax)),
                            "idle_unknown", "idle", "unknown", "none")

    if scenario == "idle_canvas":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 110, 80)
        scene["widgets"].append({"kind": "canvas", "rect": rect,
                                 "content": [{"text": _txt(rng, "Card", "卡片", chinese)} for _ in range(3)]})
        ax["cursor"] = (float(rect[0] + 10), float(rect[1] + 10))
        before_scene = after_scene = scene
        target_rect = rect
        return _make_labels(finish(before_scene, after_scene, target_rect, ax, _copy_ax(ax)),
                            "idle_canvas", "idle", "canvas", "none")

    if scenario == "wait_loading":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 100, 72)
        scene["widgets"].append({"kind": "canvas", "rect": rect, "content": [{"text": ""}] * 2})
        after = _copy_scene(scene)
        cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        after["spinner"] = (cx, cy, 16, 0.0)
        before_ax = _copy_ax(ax)
        after_ax = _copy_ax(ax)
        after_ax["loading_present"] = True
        after_ax["anim_phase"] = 0.25
        after_ax["cursor"] = (float(cx), float(cy))
        before_ax["cursor"] = after_ax["cursor"]
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, before_ax, after_ax, n_anim=1),
                            "wait_loading", "wait", "canvas", "loading")

    if scenario in ("type_textfield", "type_searchbox"):
        kind = "textfield" if scenario == "type_textfield" else "searchbox"
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 130, 30)
        w = {"kind": kind, "rect": rect, "state": {"text": "", "focus": True}}
        scene["widgets"].append(w)
        after = _copy_scene(scene)
        if kind == "textfield":
            new_text = _txt(rng, rng.choice(["hello", "alice@x.io", "report 2026"]),
                            "你好世界", chinese)
        else:
            new_text = _txt(rng, rng.choice(["weather", "fim model", "search"]),
                            "搜索意图", chinese)
        after["widgets"][-1]["state"]["text"] = new_text
        before_ax = _copy_ax(ax)
        after_ax = _copy_ax(ax)
        before_ax["focused"] = kind
        after_ax["focused"] = kind
        after_ax["text"] = new_text
        if kind == "searchbox":
            after_ax["search_text"] = new_text
        after_ax["text_changed"] = True
        after_ax["focus_ring"] = True
        after_ax["cursor"] = (float(rect[2] - 12), float((rect[1] + rect[3]) // 2))
        before_ax["cursor"] = after_ax["cursor"]
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, before_ax, after_ax),
                            scenario, "type", kind, "text_change")

    if scenario == "click_button":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 76, 30)
        scene["widgets"].append({"kind": "button", "rect": rect,
                                 "text": _txt(rng, "Submit", "提交", chinese),
                                 "color": _rand_color(rng, 50, 180),
                                 "state": {"focus": False, "pressed": False}})
        after = _copy_scene(scene)
        after["widgets"][-1]["state"] = {"focus": True, "pressed": True}
        after_ax = _copy_ax(ax)
        after_ax["focused"] = "button"
        after_ax["focus_ring"] = True
        after_ax["click_count"] = 1
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "click", "button", "focus")

    if scenario == "click_textfield":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 130, 30)
        scene["widgets"].append({"kind": "textfield", "rect": rect,
                                 "state": {"text": _txt(rng, "name", "姓名", chinese), "focus": False}})
        after = _copy_scene(scene)
        after["widgets"][-1]["state"]["focus"] = True
        after_ax = _copy_ax(ax)
        after_ax["focused"] = "textfield"
        after_ax["focus_ring"] = True
        after_ax["click_count"] = 1
        after_ax["text"] = after["widgets"][-1]["state"]["text"]
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "click", "textfield", "focus")

    if scenario == "click_link":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 70, 20)
        scene["widgets"].append({"kind": "link", "rect": rect,
                                 "text": _txt(rng, "Details", "详情", chinese),
                                 "state": {"focus": False}})
        after = _copy_scene(scene)
        after["widgets"][-1]["state"]["focus"] = True
        after_ax = _copy_ax(ax)
        after_ax["focused"] = "link"
        after_ax["focus_ring"] = True
        after_ax["click_count"] = 1
        after_ax["cursor"] = (float(rect[0] + 20), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "click", "link", "focus")

    if scenario == "click_item":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 120, 30)
        scene["widgets"].append({"kind": "item", "rect": rect,
                                 "text": _txt(rng, "Invoice", "发票", chinese),
                                 "color": _rand_color(rng, 50, 180),
                                 "state": {"selected": False}})
        after = _copy_scene(scene)
        after["widgets"][-1]["state"]["selected"] = True
        after_ax = _copy_ax(ax)
        after_ax["selection_present"] = True
        after_ax["click_count"] = 1
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "click", "item", "selection")

    if scenario == "click_menu":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 110, 78)
        rows = [_txt(rng, f"Option {i}", f"选项{i}", chinese) for i in range(4)]
        scene["widgets"].append({"kind": "menu", "rect": rect, "rows": rows,
                                 "state": {"selected": None, "scroll": 0}})
        after = _copy_scene(scene)
        after["widgets"][-1]["state"]["selected"] = rng.randint(0, 3)
        after_ax = _copy_ax(ax)
        after_ax["menu_open"] = True
        after_ax["selection_present"] = True
        after_ax["click_count"] = 1
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "click", "menu", "selection")

    if scenario == "selection_link":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 76, 20)
        scene["widgets"].append({"kind": "link", "rect": rect,
                                 "text": _txt(rng, "Select me", "选中文本", chinese),
                                 "state": {"focus": False, "selected": False}})
        after = _copy_scene(scene)
        after["widgets"][-1]["state"] = {"focus": False, "selected": True}
        # Render selection as a highlight box behind text
        after["widgets"][-1]["highlight"] = True
        after_ax = _copy_ax(ax)
        after_ax["selection_present"] = True
        after_ax["click_count"] = 1
        after_ax["cursor"] = (float(rect[0] + 25), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        # Add highlight rendering support inline by converting to item-like overlay
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "click", "link", "selection")

    if scenario in ("scroll_canvas", "scroll_menu", "scroll_item"):
        scene = _base(rng, chinese, 1)
        if scenario == "scroll_canvas":
            kind = "canvas"
            rect = _clamp_rect(rng, 120, 86)
            rows = [{"text": _txt(rng, f"Row {i}", f"行{i}", chinese)} for i in range(7)]
            scene["widgets"].append({"kind": kind, "rect": rect, "content": rows,
                                     "state": {"scroll": 0}})
            after = _copy_scene(scene)
            after["widgets"][-1]["state"]["scroll"] = 24
            comp = "canvas"
        elif scenario == "scroll_menu":
            kind = "menu"
            rect = _clamp_rect(rng, 110, 72)
            rows = [_txt(rng, f"Item {i}", f"条目{i}", chinese) for i in range(6)]
            scene["widgets"].append({"kind": kind, "rect": rect, "rows": rows,
                                     "state": {"scroll": 0, "selected": None}})
            after = _copy_scene(scene)
            after["widgets"][-1]["state"]["scroll"] = 18
            comp = "menu"
        else:
            kind = "item"
            rect = _clamp_rect(rng, 120, 30)
            scene["widgets"].append({"kind": kind, "rect": rect,
                                     "text": _txt(rng, "Entry A", "条目A", chinese),
                                     "color": _rand_color(rng, 50, 180),
                                     "state": {"selected": False, "shift": 0}})
            after = _copy_scene(scene)
            after["widgets"][-1]["rect"] = [rect[0], rect[1] - 16, rect[2], rect[3] - 16]
            comp = "item"
        after_ax = _copy_ax(ax)
        after_ax["scroll_offset"] = 24.0
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "scroll", comp, "scroll")

    if scenario == "confirm_dialog":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 140, 90)
        after = _copy_scene(scene)
        after["dim"] = True
        after["widgets"].append({"kind": "dialog", "rect": rect,
                                 "title": _txt(rng, "Confirm", "确认", chinese),
                                 "body": _txt(rng, "Delete file?", "删除文件？", chinese),
                                 "buttons": [_txt(rng, "OK", "确定", chinese),
                                             _txt(rng, "Cancel", "取消", chinese)]})
        after_ax = _copy_ax(ax)
        after_ax["modal_present"] = True
        after_ax["backdrop_dim"] = True
        after_ax["focused"] = "dialog"
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "confirm", "dialog", "modal")

    if scenario == "dismiss_dialog":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 140, 90)
        scene["dim"] = True
        scene["widgets"].append({"kind": "dialog", "rect": rect,
                                 "title": _txt(rng, "Confirm", "确认", chinese),
                                 "body": _txt(rng, "Save changes?", "保存修改？", chinese),
                                 "buttons": [_txt(rng, "OK", "确定", chinese),
                                             _txt(rng, "Cancel", "取消", chinese)]})
        after = _base(rng, chinese, 1)
        before_ax = _copy_ax(ax)
        before_ax["modal_present"] = True
        before_ax["backdrop_dim"] = True
        before_ax["focused"] = "dialog"
        after_ax = _copy_ax(ax)
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        before_ax["cursor"] = after_ax["cursor"]
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, before_ax, after_ax),
                            scenario, "dismiss", "dialog", "disappear")

    if scenario == "dismiss_menu":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 110, 74)
        rows = [_txt(rng, f"Action {i}", f"操作{i}", chinese) for i in range(4)]
        scene["widgets"].append({"kind": "menu", "rect": rect, "rows": rows,
                                 "state": {"selected": None, "scroll": 0}})
        after = _base(rng, chinese, 1)
        before_ax = _copy_ax(ax)
        before_ax["menu_open"] = True
        before_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        after_ax = _copy_ax(ax)
        after_ax["cursor"] = before_ax["cursor"]
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, before_ax, after_ax),
                            scenario, "dismiss", "menu", "disappear")

    if scenario == "navigate_canvas":
        scene = _base(rng, chinese, 1)
        rect = _clamp_rect(rng, 130, 90)
        rows = [{"text": _txt(rng, f"Old {i}", f"旧{i}", chinese)} for i in range(4)]
        scene["widgets"].append({"kind": "canvas", "rect": rect, "content": rows})
        after = _copy_scene(scene)
        new_rows = [{"text": _txt(rng, f"New {i}", f"新{i}", chinese)} for i in range(4)]
        after["widgets"][-1]["content"] = new_rows
        after["widgets"][-1]["new_panel"] = _txt(rng, "Welcome", "欢迎", chinese)
        after_ax = _copy_ax(ax)
        after_ax["cursor"] = (float((rect[0] + rect[2]) // 2), float((rect[1] + rect[3]) // 2))
        target_rect = rect
        return _make_labels(finish(scene, after, target_rect, _copy_ax(ax), after_ax),
                            scenario, "navigate", "canvas", "appear")

    raise ValueError(f"unknown scenario: {scenario}")


def _copy_ax(ax: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(ax))


def _make_labels(sample: dict[str, Any], scenario: str, intent: str,
                 component: str, change_type: str) -> dict[str, Any]:
    sample["meta"] = {"scenario": scenario}
    sample["labels"] = {
        "change_type": change_type,
        "component": component,
        "intent": intent,
    }
    return sample


SCENARIOS = [
    "idle_unknown", "idle_canvas", "wait_loading",
    "type_textfield", "type_searchbox",
    "click_button", "click_textfield", "click_link", "click_item", "click_menu",
    "selection_link",
    "scroll_canvas", "scroll_menu", "scroll_item",
    "confirm_dialog", "dismiss_dialog", "dismiss_menu",
    "navigate_canvas",
]


def generate_sample(seed: int, scenario: str | None = None,
                    chinese: bool = False, real_bg_dir: str | Path | None = None,
                    bg_pool: list[Image.Image] | None = None) -> dict[str, Any]:
    """Generate one deterministic sample (PIL frame crop, temporal stack, ax, labels).

    If ``bg_pool`` (or ``real_bg_dir``) is given, synthetic widgets are composited
    onto a real desktop screenshot crop instead of a flat colour background, so the
    model sees realistic textures/text/clutter while labels stay exact.
    """
    rng = random.Random(seed)
    if scenario is None:
        scenario = rng.choice(SCENARIOS)
    pool = bg_pool if bg_pool is not None else (load_real_backgrounds(real_bg_dir) if real_bg_dir else [])
    bg_image = _sample_background(pool, seed) if pool else None
    raw = _build_sample(rng, scenario, chinese, bg_image=bg_image)
    box = raw["box"]
    frames: list[Image.Image] = raw["frames"]
    # frames has SEQ_LEN+1 entries: first SEQ_LEN are history, last is current.
    history = frames[:SEQ_LEN]
    current = frames[-1]
    crop = current.crop(box)
    temporal = []
    for fr in history:
        g = fr.crop(box).convert("L").resize((SEQ_SIZE, SEQ_SIZE), Image.BILINEAR)
        temporal.append(np.asarray(g, dtype=np.uint8))
    temporal_arr = np.stack(temporal, axis=0)  # (8, 64, 64) uint8
    ax_vec = ax_to_features(raw["after_ax"])
    labels = raw["labels"]
    return {
        "crop": crop,
        "temporal": temporal_arr,
        "ax": ax_vec,
        "labels": labels,
        "labels_idx": {
            "change_type": CHANGE_TO_IDX[labels["change_type"]],
            "component": COMPONENT_TO_IDX[labels["component"]],
            "intent": INTENT_TO_IDX[labels["intent"]],
        },
        "ax_raw": raw["after_ax"],
        "meta": {"scenario": raw["meta"]["scenario"], "seed": seed,
                 "bg": "real" if bg_image is not None else "synth"},
    }


def _balanced_scenario_list(rng: random.Random, n: int) -> list[str]:
    base = list(SCENARIOS)
    rng.shuffle(base)
    out = []
    while len(out) < n:
        out.extend(base)
    out = out[:n]
    rng.shuffle(out)
    return out


def generate_dataset(out_dir: str | Path, n_train: int = 800, n_val: int = 200,
                     seed: int = 42, chinese: bool = False,
                     overwrite: bool = False,
                     real_bg_dir: str | Path | None = None,
                     real_ratio: float = 0.0, max_bg: int = 80) -> dict[str, Any]:
    """Generate a reproducible synthetic dataset on disk.

    Writes:
      <out>/images/<id>.png        128x128 RGB current crop
      <out>/seq/<id>.npy           8x64x64 uint8 previous frames
      <out>/labels.jsonl           one JSON record per sample
      <out>/manifest.json          metadata + content hash
    """
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        manifest = out_path / "manifest.json"
        if manifest.exists():
            return json.loads(manifest.read_text(encoding="utf-8"))
        raise FileExistsError(f"{out_path} exists and is non-empty; use overwrite=True")
    (out_path / "images").mkdir(parents=True, exist_ok=True)
    (out_path / "seq").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    total = n_train + n_val
    scenarios = _balanced_scenario_list(rng, total)

    # Stratified split: distribute val quota round-robin across scenarios.
    per_scenario: dict[str, list[int]] = {}
    for i, sc in enumerate(scenarios):
        per_scenario.setdefault(sc, []).append(i)
    sc_names = sorted(per_scenario)
    rng.shuffle(sc_names)
    quotas = {sc: 0 for sc in sc_names}
    remaining_val = min(n_val, total)
    while remaining_val > 0:
        progressed = False
        for sc in sc_names:
            if remaining_val == 0:
                break
            if quotas[sc] < len(per_scenario[sc]):
                quotas[sc] += 1
                remaining_val -= 1
                progressed = True
        if not progressed:
            break
    val_indices: set[int] = set()
    for sc in sc_names:
        val_indices.update(per_scenario[sc][:quotas[sc]])

    real_pool = load_real_backgrounds(real_bg_dir, max_bg) if (real_bg_dir and real_ratio > 0) else []
    mix_rng = random.Random(seed * 131 + 7)
    use_real = [bool(real_pool) and (mix_rng.random() < float(real_ratio)) for _ in range(total)]

    records = []
    hasher = hashlib.sha256()
    for i, sc in enumerate(scenarios):
        split = "val" if i in val_indices else "train"
        sample_seed = seed * 1_000_003 + i
        s = generate_sample(sample_seed, scenario=sc, chinese=chinese,
                            bg_pool=(real_pool if use_real[i] else []))
        sid = f"{split}_{i:06d}"
        img_rel = f"images/{sid}.png"
        seq_rel = f"seq/{sid}.npy"
        s["crop"].save(out_path / img_rel)
        np.save(out_path / seq_rel, s["temporal"])
        rec = {
            "id": sid,
            "split": split,
            "frame": img_rel,
            "temporal": seq_rel,
            "ax": [round(float(v), 5) for v in s["ax"]],
            "labels": s["labels"],
            "labels_idx": s["labels_idx"],
            "meta": s["meta"],
        }
        records.append(rec)
        hasher.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        hasher.update(s["temporal"].tobytes())

    labels_path = out_path / "labels.jsonl"
    with labels_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "version": 1,
        "seed": seed,
        "n_train": sum(1 for r in records if r["split"] == "train"),
        "n_val": sum(1 for r in records if r["split"] == "val"),
        "chinese": chinese,
        "cjk_font": cjk_font_path() if chinese else None,
        "image_size": IMAGE_SIZE,
        "seq_len": SEQ_LEN,
        "seq_size": SEQ_SIZE,
        "ax_dim": AX_DIM,
        "classes": {
            "change_type": CHANGE_TYPES,
            "component": COMPONENTS,
            "intent": INTENTS,
        },
        "scenarios": SCENARIOS,
        "real_bg_dir": str(real_bg_dir) if real_bg_dir else None,
        "real_ratio": float(real_ratio) if real_pool else 0.0,
        "real_count": int(sum(use_real)),
        "content_sha256": hasher.hexdigest(),
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic FIM dataset")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "synth"))
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chinese", action="store_true", help="render Chinese UI text when a CJK font is available")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    m = generate_dataset(args.out, args.n_train, args.n_val, args.seed,
                         chinese=args.chinese, overwrite=args.overwrite)
    print(json.dumps({k: m[k] for k in ("seed", "n_train", "n_val", "content_sha256")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
