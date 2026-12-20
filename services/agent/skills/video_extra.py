"""Extra ffmpeg video ops beyond the core set (crop/rotate/flip/mute/music/volume)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .video_edit import VideoEditError, _find_binary, _run_ffmpeg, default_output_path, ffprobe_metadata

EXTRA_OPS = ("crop", "rotate", "flip", "mute", "add_music", "volume")


def _meta(path: str | Path) -> dict[str, Any]:
    try:
        return ffprobe_metadata(path)
    except Exception:
        return {}


def crop(input: str | Path, output: str | Path, *, width: int, height: int, x: int = 0, y: int = 0) -> str:
    src = Path(input).expanduser().resolve()
    if not src.is_file():
        raise VideoEditError(f"找不到输入视频：{src}")
    if width <= 0 or height <= 0 or x < 0 or y < 0:
        raise VideoEditError("crop 需要正整数 width/height 和非负 x/y")
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg([
        "-i", str(src),
        "-vf", f"crop={width}:{height}:{x}:{y}",
        "-c:a", "copy", "-y", str(out),
    ])
    return str(out)


def rotate(input: str | Path, output: str | Path, *, degrees: int = 90) -> str:
    src = Path(input).expanduser().resolve()
    if not src.is_file():
        raise VideoEditError(f"找不到输入视频：{src}")
    deg = int(degrees) % 360
    table = {
        90: "transpose=1",
        180: "transpose=1,transpose=1",
        270: "transpose=2",
    }
    if deg == 0:
        vf = "null"
    elif deg in table:
        vf = table[deg]
    else:
        vf = f"rotate={deg}*PI/180"
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(["-i", str(src), "-vf", vf, "-c:a", "copy", "-y", str(out)])
    return str(out)


def flip(input: str | Path, output: str | Path, *, axis: str = "h") -> str:
    src = Path(input).expanduser().resolve()
    if not src.is_file():
        raise VideoEditError(f"找不到输入视频：{src}")
    vf = "vflip" if str(axis).lower().startswith("v") else "hflip"
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(["-i", str(src), "-vf", vf, "-c:a", "copy", "-y", str(out)])
    return str(out)


def mute(input: str | Path, output: str | Path) -> str:
    src = Path(input).expanduser().resolve()
    if not src.is_file():
        raise VideoEditError(f"找不到输入视频：{src}")
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(["-i", str(src), "-an", "-c:v", "copy", "-y", str(out)])
    return str(out)


def add_music(input: str | Path, music: str | Path, output: str | Path, *, volume: float = 0.25) -> str:
    src = Path(input).expanduser().resolve()
    bgm = Path(music).expanduser().resolve()
    if not src.is_file():
        raise VideoEditError(f"找不到输入视频：{src}")
    if not bgm.is_file():
        raise VideoEditError(f"找不到背景音乐：{bgm}")
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    vol = max(0.0, min(2.0, float(volume)))
    _run_ffmpeg([
        "-i", str(src), "-stream_loop", "-1", "-i", str(bgm),
        "-filter_complex", f"[1:a]volume={vol}[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-shortest", "-y", str(out),
    ])
    return str(out)


def volume(input: str | Path, output: str | Path, *, factor: float = 1.0) -> str:
    src = Path(input).expanduser().resolve()
    if not src.is_file():
        raise VideoEditError(f"找不到输入视频：{src}")
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg([
        "-i", str(src),
        "-filter_complex", f"[0:a]volume={float(factor)}[aout]",
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-y", str(out),
    ])
    return str(out)


def run_extra_op(op: str, inputs: list[str], output: str, params: dict[str, Any]) -> str:
    if not inputs:
        raise VideoEditError(f"{op} 需要输入视频")
    src = inputs[0]
    if op == "crop":
        meta = _meta(src)
        w = int(params.get("width") or meta.get("width") or 0)
        h = int(params.get("height") or meta.get("height") or 0)
        if w <= 0 or h <= 0:
            raise VideoEditError("crop 缺少有效的 width/height")
        return crop(src, output, width=w, height=h, x=int(params.get("x", 0)), y=int(params.get("y", 0)))
    if op == "rotate":
        return rotate(src, output, degrees=int(params.get("degrees", 90)))
    if op == "flip":
        return flip(src, output, axis=str(params.get("axis", "h")))
    if op == "mute":
        return mute(src, output)
    if op == "add_music":
        music = params.get("music")
        if not music:
            raise VideoEditError("add_music 需要 music 路径")
        return add_music(src, music, output, volume=float(params.get("volume", 0.25)))
    if op == "volume":
        return volume(src, output, factor=float(params.get("factor", 1.0)))
    raise VideoEditError(f"不支持的扩展操作：{op}")
