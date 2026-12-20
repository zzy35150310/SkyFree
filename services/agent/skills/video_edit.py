"""本地视频剪辑技能：基于 ffmpeg / ffprobe 的原子操作、自然语言解析与执行。

所有 ffmpeg 调用都通过 argv 列表执行（不使用 shell=True），
失败时抛出 VideoEditError 并附带 stderr 尾部信息便于排查。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "VideoEditError",
    "OPS",
    "VIDEO_EXTS",
    "ffprobe_metadata",
    "trim",
    "concat",
    "extract_audio",
    "to_gif",
    "compress",
    "resize",
    "add_subtitles",
    "extract_frame",
    "speed",
    "parse_video_task",
    "run_video_plan",
    "execute_video_task",
    "is_video_task",
    "default_output_path",
]

VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".flv",
    ".wmv",
    ".ts",
    ".3gp",
}

OPS = (
    "trim",
    "concat",
    "extract_audio",
    "to_gif",
    "compress",
    "resize",
    "add_subtitles",
    "extract_frame",
    "speed",
)

# 默认输出后缀与扩展名：与输入同目录，加后缀，避免覆盖原文件。
DEFAULT_SUFFIXES: dict[str, tuple[str, str]] = {
    "trim": ("_trim", ".mp4"),
    "concat": ("_concat", ".mp4"),
    "extract_audio": ("_audio", ".m4a"),
    "to_gif": ("_gif", ".gif"),
    "compress": ("_compressed", ".mp4"),
    "resize": ("_resized", ".mp4"),
    "add_subtitles": ("_subtitled", ".mp4"),
    "extract_frame": ("_frame", ".png"),
    "speed": ("_speed", ".mp4"),
}


class VideoEditError(RuntimeError):
    """视频处理失败（输入缺失、ffmpeg 报错、参数非法等）。"""


# ---------------------------------------------------------------------------
# 基础工具：二进制查找、ffmpeg 调用、路径校验
# ---------------------------------------------------------------------------


def _find_binary(name: str) -> str:
    env_key = name.upper() + "_BIN"
    env_val = os.environ.get(env_key) or os.environ.get(name.upper())
    if env_val:
        return env_val
    found = shutil.which(name)
    if found:
        return found
    for base in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"):
        candidate = Path(base) / name
        if candidate.is_file():
            return str(candidate)
    raise VideoEditError(f"未找到 {name}，请先安装 ffmpeg（macOS: brew install ffmpeg）")


def _stderr_tail(stderr: str | bytes | None, limit: int = 1200) -> str:
    if stderr is None:
        return ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    return stderr.strip()[-limit:]


def _run_ffmpeg(
    args: Sequence[Any],
    *,
    cwd: Path | str | None = None,
    timeout: int = 900,
) -> None:
    argv = [_find_binary("ffmpeg"), *[str(a) for a in args]]
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd is not None else None,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise VideoEditError("未找到 ffmpeg 可执行文件") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoEditError(f"ffmpeg 执行超时（>{timeout}s）") from exc
    if proc.returncode != 0:
        tail = _stderr_tail(proc.stderr or proc.stdout)
        raise VideoEditError(f"ffmpeg 执行失败（退出码 {proc.returncode}）：{tail}")


def _fmt_num(value: float | int) -> str:
    """格式化数字，去掉多余的 0 且避免科学计数法。"""
    if isinstance(value, int):
        return str(value)
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _to_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise VideoEditError(f"参数 {name} 不是有效数字：{value!r}") from exc


def _to_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise VideoEditError(f"参数 {name} 不是有效整数：{value!r}") from exc


def _require_file(path: str | Path, label: str = "输入文件") -> Path:
    p = Path(path).expanduser()
    if not p.exists():
        raise VideoEditError(f"{label}不存在：{path}")
    if not p.is_file():
        raise VideoEditError(f"{label}不是文件：{path}")
    return p.resolve()


def _same_path(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(str(a.expanduser().resolve())) == os.path.normcase(
            str(b.expanduser().resolve())
        )
    except OSError:
        return str(a) == str(b)


def _prepare_output(inputs: Sequence[Path], output: str | Path) -> Path:
    out = Path(output).expanduser()
    if out.exists() and out.is_dir():
        raise VideoEditError(f"输出路径是目录：{output}")
    for inp in inputs:
        if _same_path(out, inp):
            raise VideoEditError(f"输出路径不能覆盖输入文件：{output}")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VideoEditError(f"创建输出目录失败：{exc}") from exc
    return out.resolve()


def _ensure_output(out: Path) -> None:
    if not out.exists() or out.stat().st_size == 0:
        raise VideoEditError(f"ffmpeg 未生成有效输出文件：{out}")


def default_output_path(input_path: str | Path, op: str, ext: str | None = None) -> Path:
    """按操作类型生成默认输出路径（同目录 + 后缀，不覆盖输入文件）。"""
    if op not in DEFAULT_SUFFIXES:
        raise VideoEditError(f"不支持的操作：{op}")
    suffix, default_ext = DEFAULT_SUFFIXES[op]
    src = Path(input_path).expanduser()
    out_ext = ext or default_ext or src.suffix or ".mp4"
    if not out_ext.startswith("."):
        out_ext = "." + out_ext
    out = src.with_name(f"{src.stem}{suffix}{out_ext}")
    if _same_path(out, src):
        out = src.with_name(f"{src.stem}{suffix}_out{out_ext}")
    return out


# ---------------------------------------------------------------------------
# ffprobe 元数据
# ---------------------------------------------------------------------------


def _parse_fraction(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            den_f = float(den)
            if den_f == 0:
                return None
            result = float(num) / den_f
        else:
            result = float(text)
    except (ValueError, ZeroDivisionError):
        return None
    if result <= 0:
        return None
    return result


def ffprobe_metadata(path: str | Path) -> dict[str, Any]:
    """读取视频元数据：duration / width / height / fps / has_audio。"""
    src = _require_file(path, "媒体文件")
    argv = [
        _find_binary("ffprobe"),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(src),
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    except FileNotFoundError as exc:
        raise VideoEditError("未找到 ffprobe 可执行文件") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoEditError(f"ffprobe 执行超时：{src}") from exc
    if proc.returncode != 0:
        tail = _stderr_tail(proc.stderr)
        raise VideoEditError(f"ffprobe 解析失败：{src}：{tail}")
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise VideoEditError(f"ffprobe 输出不是有效 JSON：{src}") from exc

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration: float | None = None
    duration_candidates: list[Any] = [fmt.get("duration")]
    if video:
        duration_candidates.append(video.get("duration"))
    if audio:
        duration_candidates.append(audio.get("duration"))
    for candidate in duration_candidates:
        if candidate is None:
            continue
        try:
            duration = float(candidate)
            break
        except (TypeError, ValueError):
            continue
    if duration is not None and duration < 0:
        duration = None

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    if video:
        try:
            width = int(video["width"]) if video.get("width") is not None else None
        except (TypeError, ValueError):
            width = None
        try:
            height = int(video["height"]) if video.get("height") is not None else None
        except (TypeError, ValueError):
            height = None
        for key in ("avg_frame_rate", "r_frame_rate"):
            fps = _parse_fraction(video.get(key))
            if fps:
                break

    return {
        "path": str(src),
        "duration": round(duration, 3) if duration is not None else None,
        "width": width,
        "height": height,
        "fps": round(fps, 3) if fps else None,
        "has_audio": audio is not None,
    }


# ---------------------------------------------------------------------------
# 原子操作
# ---------------------------------------------------------------------------


def _normalize_trim_window(
    start: Any = None, end: Any = None, duration: Any = None
) -> tuple[float | None, float | None]:
    """规整裁剪窗口，返回 (start, clip_duration)。"""
    s = _to_float(start, "start")
    e = _to_float(end, "end")
    d = _to_float(duration, "duration")
    if s is not None and s < 0:
        raise VideoEditError("start 不能为负数")
    if e is not None and e < 0:
        raise VideoEditError("end 不能为负数")
    if d is not None and d <= 0:
        raise VideoEditError("duration 必须大于 0")
    if d is not None and e is not None:
        raise VideoEditError("end 与 duration 只能指定一个")
    if e is not None:
        base = s or 0.0
        if e <= base:
            raise VideoEditError("end 必须大于 start")
        d = e - base
    if d is not None and d <= 0:
        raise VideoEditError("裁剪时长必须大于 0")
    return s, d


def trim(
    input: str | Path,
    output: str | Path,
    start: float | None = None,
    end: float | None = None,
    duration: float | None = None,
) -> str:
    """裁剪视频：支持 start/end 或 start/duration。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    s, clip_duration = _normalize_trim_window(start, end, duration)

    args: list[Any] = ["-y"]
    if s is not None and s > 0:
        args += ["-ss", _fmt_num(s)]
    args += ["-i", str(src)]
    if clip_duration is not None:
        args += ["-t", _fmt_num(clip_duration)]
    args += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


def concat(inputs: Sequence[str | Path], output: str | Path) -> str:
    """拼接多个视频（统一分辨率/帧率/音频参数后重编码）。"""
    if not inputs:
        raise VideoEditError("拼接需要至少两个输入视频")
    if len(inputs) == 1:
        raise VideoEditError("拼接需要至少两个输入视频")
    srcs = [_require_file(p, "输入视频") for p in inputs]
    out = _prepare_output(srcs, output)
    metas = [ffprobe_metadata(p) for p in srcs]

    base = metas[0]
    width = int(base.get("width") or 640)
    height = int(base.get("height") or 360)
    width = width - (width % 2) if width > 2 else 2
    height = height - (height % 2) if height > 2 else 2
    fps = float(base.get("fps") or 30.0)
    any_audio = any(bool(m.get("has_audio")) for m in metas)

    args: list[Any] = ["-y"]
    for src in srcs:
        args += ["-i", str(src)]

    filter_parts: list[str] = []
    concat_labels: list[str] = []
    next_input_idx = len(srcs)
    for idx, meta in enumerate(metas):
        filter_parts.append(
            f"[{idx}:v:0]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={_fmt_num(fps)},"
            f"format=yuv420p[v{idx}]"
        )
        if any_audio:
            if meta.get("has_audio"):
                audio_idx = idx
            else:
                dur = float(meta.get("duration") or 1.0)
                args += [
                    "-f",
                    "lavfi",
                    "-t",
                    _fmt_num(max(dur, 0.1)),
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=44100",
                ]
                audio_idx = next_input_idx
                next_input_idx += 1
            filter_parts.append(
                f"[{audio_idx}:a:0]aformat=sample_rates=44100:channel_layouts=stereo,"
                f"aresample=async=1[a{idx}]"
            )
            concat_labels.append(f"[v{idx}][a{idx}]")
        else:
            concat_labels.append(f"[v{idx}]")

    n = len(srcs)
    if any_audio:
        filter_parts.append(
            "".join(concat_labels) + f"concat=n={n}:v=1:a=1[vout][aout]"
        )
        maps = ["-map", "[vout]", "-map", "[aout]"]
    else:
        filter_parts.append(
            "".join(concat_labels) + f"concat=n={n}:v=1:a=0[vout]"
        )
        maps = ["-map", "[vout]"]

    args += [
        "-filter_complex",
        ";".join(filter_parts),
        *maps,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
    ]
    if any_audio:
        args += ["-c:a", "aac", "-b:a", "128k"]
    args += ["-movflags", "+faststart", str(out)]
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


def extract_audio(input: str | Path, output: str | Path) -> str:
    """提取音频轨（按输出扩展名选择编码）。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    suffix = out.suffix.lower()
    if suffix == ".wav":
        codec = ["-c:a", "pcm_s16le"]
    elif suffix == ".mp3":
        codec = ["-c:a", "libmp3lame", "-q:a", "2"]
    elif suffix == ".flac":
        codec = ["-c:a", "flac"]
    else:
        codec = ["-c:a", "aac", "-b:a", "192k"]
    _run_ffmpeg(["-y", "-i", str(src), "-vn", *codec, str(out)])
    _ensure_output(out)
    return str(out)


def to_gif(
    input: str | Path,
    output: str | Path,
    fps: float = 12,
    width: int = 480,
    start: float | None = None,
    duration: float | None = None,
) -> str:
    """视频转 GIF（调色板优化）。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    fps_f = _to_float(fps, "fps")
    width_i = _to_int(width, "width")
    if fps_f is None or fps_f <= 0:
        raise VideoEditError("fps 必须大于 0")
    if width_i is None or width_i <= 0:
        raise VideoEditError("width 必须大于 0")
    s = _to_float(start, "start")
    d = _to_float(duration, "duration")
    if s is not None and s < 0:
        raise VideoEditError("start 不能为负数")
    if d is not None and d <= 0:
        raise VideoEditError("duration 必须大于 0")

    args: list[Any] = ["-y"]
    if s is not None and s > 0:
        args += ["-ss", _fmt_num(s)]
    args += ["-i", str(src)]
    if d is not None:
        args += ["-t", _fmt_num(d)]
    vf = (
        f"fps={_fmt_num(fps_f)},scale={width_i}:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer"
    )
    args += ["-an", "-filter_complex", vf, "-loop", "0", str(out)]
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


def compress(
    input: str | Path, output: str | Path, crf: int = 28
) -> str:
    """H.264 压缩（CRF 越大体积越小）。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    crf_i = _to_int(crf, "crf")
    if crf_i is None or not (0 <= crf_i <= 51):
        raise VideoEditError("crf 必须在 0-51 之间")
    args = [
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-crf",
        str(crf_i),
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


def resize(
    input: str | Path,
    output: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """调整分辨率；只给一边时另一边按比例自动计算（偶数）。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    w = _to_int(width, "width")
    h = _to_int(height, "height")
    if w is None and h is None:
        raise VideoEditError("resize 至少需要 width 或 height 之一")
    if w is not None and w <= 0:
        raise VideoEditError("width 必须大于 0")
    if h is not None and h <= 0:
        raise VideoEditError("height 必须大于 0")
    if w is not None and h is not None:
        scale = f"{w}:{h}"
    elif w is not None:
        scale = f"{w}:-2"
    else:
        scale = f"-2:{h}"
    args = [
        "-y",
        "-i",
        str(src),
        "-vf",
        f"scale={scale}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(out),
    ]
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


def _soft_mux_subtitles(src: Path, srt: Path, out: Path) -> None:
    """无 libass 时的降级方案：把字幕作为软字幕轨封装进容器。"""
    ext = out.suffix.lower()
    if ext in {".mp4", ".m4v", ".mov"}:
        codec = "mov_text"
    elif ext == ".webm":
        codec = "webvtt"
    else:
        codec = "srt"
    args: list[Any] = [
        "-y",
        "-i",
        str(src),
        "-i",
        str(srt),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map",
        "1:0",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-c:s",
        codec,
        "-metadata:s:s:0",
        "language=chi",
    ]
    if ext in {".mp4", ".m4v", ".mov"}:
        args += ["-movflags", "+faststart"]
    args.append(str(out))
    _run_ffmpeg(args)
    _ensure_output(out)


def add_subtitles(
    input: str | Path, output: str | Path, srt_path: str | Path
) -> str:
    """给视频加字幕：优先烧录（subtitles 滤镜），环境缺 libass 时降级为软字幕轨。"""
    src = _require_file(input)
    srt = _require_file(srt_path, "字幕文件")
    out = _prepare_output([src], output)

    # 先把字幕复制到临时目录并用相对名，避免 ffmpeg 滤镜路径转义问题。
    with tempfile.TemporaryDirectory(prefix="skyfree_sub_") as tmp:
        tmp_dir = Path(tmp)
        local_srt = tmp_dir / "subtitles.srt"
        shutil.copyfile(srt, local_srt)
        burn_args: list[Any] = [
            "-y",
            "-i",
            str(src),
            "-vf",
            "subtitles=subtitles.srt",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(out),
        ]
        try:
            _run_ffmpeg(burn_args, cwd=tmp_dir)
            _ensure_output(out)
            return str(out)
        except VideoEditError as exc:
            msg = str(exc)
            filter_missing = any(
                marker in msg
                for marker in (
                    "No such filter",
                    "Filter not found",
                    "Error initializing filter",
                    "Error reinitializing filters",
                    "Error parsing a filter",
                    "No option name near",
                    "Cannot find a matching stream",
                )
            )
            if not filter_missing:
                raise
            # 清理可能的半成品，再走软字幕封装。
            try:
                if out.exists():
                    out.unlink()
            except OSError:
                pass
            _soft_mux_subtitles(src, srt, out)
            return str(out)


def extract_frame(
    input: str | Path, output: str | Path, at: float = 1.0
) -> str:
    """在指定时间点截取一帧（封面/截图）。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    at_f = _to_float(at, "at")
    if at_f is None or at_f < 0:
        raise VideoEditError("at 不能为负数")
    args: list[Any] = ["-y"]
    if at_f > 0:
        args += ["-ss", _fmt_num(at_f)]
    args += ["-i", str(src), "-frames:v", "1"]
    if out.suffix.lower() in {".jpg", ".jpeg"}:
        args += ["-q:v", "2"]
    args.append(str(out))
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


def _atempo_chain(factor: float) -> str:
    """把任意倍速拆成若干 atempo(0.5~2.0) 串联。"""
    parts: list[float] = []
    remaining = factor
    guard = 0
    while remaining > 2.0 + 1e-9 and guard < 32:
        parts.append(2.0)
        remaining /= 2.0
        guard += 1
    guard = 0
    while remaining < 0.5 - 1e-9 and guard < 32:
        parts.append(0.5)
        remaining /= 0.5
        guard += 1
    parts.append(remaining)
    return ",".join(f"atempo={_fmt_num(p)}" for p in parts)


def speed(input: str | Path, output: str | Path, factor: float) -> str:
    """变速：factor>1 加速，factor<1 减速（音画同步）。"""
    src = _require_file(input)
    out = _prepare_output([src], output)
    f = _to_float(factor, "factor")
    if f is None or f <= 0:
        raise VideoEditError("factor 必须大于 0")
    meta = ffprobe_metadata(src)
    encode = [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
    ]
    if meta.get("has_audio"):
        chain = _atempo_chain(f)
        filter_complex = (
            f"[0:v:0]setpts=PTS/{_fmt_num(f)}[v];"
            f"[0:a:0]{chain}[a]"
        )
        args: list[Any] = [
            "-y",
            "-i",
            str(src),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
            *encode,
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(out),
        ]
    else:
        args = [
            "-y",
            "-i",
            str(src),
            "-vf",
            f"setpts=PTS/{_fmt_num(f)}",
            *encode,
            "-movflags",
            "+faststart",
            str(out),
        ]
    _run_ffmpeg(args)
    _ensure_output(out)
    return str(out)


# ---------------------------------------------------------------------------
# 自然语言解析
# ---------------------------------------------------------------------------

_VIDEO_EXT_PATTERN = "mp4|mov|mkv|avi|webm|m4v|flv|wmv|ts|3gp"
_SRT_EXT_PATTERN = "srt|ass|ssa|vtt"

_COLON_TIME = r"\d{1,3}:(?:\d{1,2}:)?\d{1,2}(?:\.\d+)?"
_UNIT_ALT = (
    r"(?:小时|时|分钟|分|秒钟|秒|"
    r"hours?(?![A-Za-z0-9_])|hrs?(?![A-Za-z0-9_])|h(?![A-Za-z0-9_])|"
    r"minutes?(?![A-Za-z0-9_])|mins?(?![A-Za-z0-9_])|min(?![A-Za-z0-9_])|m(?![A-Za-z0-9_])|"
    r"seconds?(?![A-Za-z0-9_])|secs?(?![A-Za-z0-9_])|sec(?![A-Za-z0-9_])|s(?![A-Za-z0-9_]))"
)
_UNIT_TIME = rf"(?:\d+(?:\.\d+)?\s*{_UNIT_ALT}(?:\s*\d+(?:\.\d+)?\s*{_UNIT_ALT})*)"
_TIME = rf"(?:{_COLON_TIME}|{_UNIT_TIME})"

_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(小时|时|分钟|分|秒钟|秒|"
    r"hours?|hrs?|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)",
    re.I,
)

# 路径/文件名（含常见媒体扩展名或绝对路径）在解析时间与参数前先屏蔽，
# 避免临时目录中的 "49h"、"20s" 之类片段被误识别成时间或倍速。
_MEDIA_EXT_PATTERN = (
    r"mp4|mov|mkv|avi|webm|m4v|flv|wmv|ts|3gp|mp3|wav|m4a|flac|srt|ass|ssa|vtt"
)
_MASK_QUOTED_PATH_RE = re.compile(
    r"""["'“‘「『`][^"'”’」』`\n]*?\.(?:"""
    + _MEDIA_EXT_PATTERN
    + r""")[^"'”’」』`\n]*?["”'’」』`]""",
    re.I,
)
_MASK_MEDIA_TOKEN_RE = re.compile(
    r"""[^\s"'“”‘’「」『』`，。；：、,;]*\.(?:"""
    + _MEDIA_EXT_PATTERN
    + r""")(?:["'”’」』`])?""",
    re.I,
)
_MASK_ABS_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_一-鿿])(?:~|\.{1,2}|/)[^\s"'“”‘’「」『』`，。；：、,;]*"""
)


def _mask_paths(text: str) -> str:
    """把文本中的路径/文件名替换为空格，保留其余文字。"""
    masked = _MASK_QUOTED_PATH_RE.sub(" ", text)
    masked = _MASK_MEDIA_TOKEN_RE.sub(" ", masked)
    masked = _MASK_ABS_PATH_RE.sub(" ", masked)
    return masked

_CN_NUM = {
    "半": 0.5,
    "一": 1.0,
    "二": 2.0,
    "两": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "七": 7.0,
    "八": 8.0,
    "九": 9.0,
    "十": 10.0,
}


def _parse_time_value(raw: str) -> float | None:
    text = (raw or "").strip()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return None
        if len(nums) == 2:
            return nums[0] * 60.0 + nums[1]
        if len(nums) == 3:
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        return None
    total = 0.0
    found = False
    for m in _UNIT_RE.finditer(text):
        value = float(m.group(1))
        unit = m.group(2).lower()
        if unit in ("小时", "时") or unit.startswith("h"):
            total += value * 3600.0
        elif unit in ("分钟", "分") or unit.startswith("min") or unit == "m":
            total += value * 60.0
        else:
            total += value
        found = True
    return total if found else None


def _parse_time_params(text: str) -> dict[str, float | None]:
    """提取裁剪/转 gif 时间：支持 '从5秒到15秒'、'10秒到20秒'、'前10秒'、'0:10'、'1分30秒' 等。"""
    t = _mask_paths(text)

    # 1) 起止区间：从 A 到 B / A 到 B
    m = re.search(
        rf"(?:从|自)?\s*(?:第\s*)?(?P<a>{_TIME})\s*"
        rf"(?:到|至|~|～|-|—|–|->|\bto\b)\s*"
        rf"(?P<b>{_TIME})",
        t,
        re.I,
    )
    if m:
        a = _parse_time_value(m.group("a"))
        b = _parse_time_value(m.group("b"))
        if a is not None and b is not None:
            if b <= a:
                raise VideoEditError("结束时间必须大于开始时间")
            return {"start": a, "end": b, "duration": None}

    # 2) 从 A 开始，持续 B
    m = re.search(
        rf"(?:从|自)\s*(?:第\s*)?(?P<start>{_TIME})\s*(?:开始|起)?"
        rf"[^0-9]{{0,10}}?(?:持续|时长|共|播放|输出)\s*(?:为|是)?\s*"
        rf"(?P<dur>{_TIME})",
        t,
        re.I,
    )
    if m:
        start = _parse_time_value(m.group("start"))
        dur = _parse_time_value(m.group("dur"))
        if start is not None and dur is not None:
            if dur <= 0:
                raise VideoEditError("裁剪时长必须大于 0")
            return {"start": start, "end": None, "duration": dur}

    # 3) 剪掉/去掉前 N 秒
    m = re.search(
        rf"(?:剪掉|去掉|删除|砍掉|跳过|skip)\s*(?:前|开头|最前)?\s*"
        rf"(?P<dur>{_TIME})",
        t,
        re.I,
    )
    if m:
        dur = _parse_time_value(m.group("dur"))
        if dur is not None:
            return {"start": dur, "end": None, "duration": None}

    # 4) 前 N 秒 / 开头 N 秒 / first N seconds
    m = re.search(
        rf"(?:前|开头|最前|最初|first)\s*(?P<dur>{_TIME})",
        t,
        re.I,
    )
    if m:
        dur = _parse_time_value(m.group("dur"))
        if dur is not None:
            return {"start": 0.0, "end": None, "duration": dur}

    # 5) 从 N 秒开始
    m = re.search(
        rf"(?:从|自)\s*(?:第\s*)?(?P<start>{_TIME})",
        t,
        re.I,
    )
    if m:
        start = _parse_time_value(m.group("start"))
        if start is not None:
            return {"start": start, "end": None, "duration": None}

    # 6) 剪成/裁剪到/截取/保留/时长 等 + 时间
    m = re.search(
        rf"(?:剪成|裁剪成|裁成|截取成|剪到|裁剪到|截到|截成|剪出|截取|剪|"
        rf"保留|只保留|取|要|输出为|输出|时长为|时长|duration|last|"
        rf"trim(?:\s*(?:to|-t))?|cut)\s*(?:为|是|成|到|to)?\s*"
        rf"(?P<dur>{_TIME})",
        t,
        re.I,
    )
    if m:
        dur = _parse_time_value(m.group("dur"))
        if dur is not None:
            return {"start": 0.0, "end": None, "duration": dur}

    # 7) 文本中任意单个时间（如 "10秒"、"0:10"、"1分30秒"）
    m = re.search(_TIME, t, re.I)
    if m:
        dur = _parse_time_value(m.group(0))
        if dur is not None:
            return {"start": 0.0, "end": None, "duration": dur}

    return {"start": None, "end": None, "duration": None}


def _detect_op(text: str) -> str | None:
    """根据关键词识别视频操作类型。"""
    t = _mask_paths(text).strip()
    low = t.lower()

    if re.search(r"(?<![a-z])gif(?![a-z])|动图|\.gif\b", low):
        return "to_gif"
    if re.search(
        r"提取音频|抽取音频|分离音频|导出音频|提取声音|导出声音|"
        r"只要音频|只要声音|音频提取|extract\s*audio|audio\s*(?:only|track)|"
        r"转(?:成|为|出)?\s*(?:mp3|wav|m4a|flac)",
        low,
    ):
        return "extract_audio"
    if re.search(
        r"加字幕|添加字幕|加上字幕|烧录字幕|嵌入字幕|配字幕|"
        r"字幕.*(?:加|添加|烧录)|add\s*subtitle|subtitle|srt",
        low,
    ):
        return "add_subtitles"
    if re.search(
        r"截封面|提取封面|封面|截帧|抽帧|截图|截一帧|取一帧|关键帧|"
        r"frame|thumbnail|poster|cover",
        low,
    ):
        return "extract_frame"
    if re.search(r"拼接|合并|连接|接起来|concat|merge|join", low):
        return "concat"
    if re.search(
        r"加速|减速|调速|倍速|放慢|慢放|快放|加快|"
        r"speed|slow\s*motion|fast\s*forward|time\s*lapse|"
        r"[一二两三四五六七八九十半]\s*倍|\d+(?:\.\d+)?\s*倍",
        low,
    ):
        return "speed"
    if re.search(
        r"调整.{0,6}(?:分辨率|尺寸|大小)|改.{0,4}(?:分辨率|尺寸)|"
        r"分辨率|尺寸|缩放|改变大小|resize|scale|"
        r"\d{2,4}\s*[x×*]\s*\d{2,4}|\d{3,4}\s*p(?![a-z])",
        low,
    ):
        return "resize"
    if re.search(
        rf"剪(?!映)|裁剪|截取|切割|截断|trim|\bcut\b|"
        rf"(?:前|开头|最前|最初)\s*{_TIME}|"
        rf"从\s*{_TIME}\s*(?:到|至)|{_TIME}\s*(?:到|至)\s*{_TIME}",
        low,
        re.I,
    ):
        return "trim"
    if re.search(
        r"压缩|变小|减小.{0,4}(?:体积|大小|文件)|瘦身|"
        r"compress|shrink|reduce\s*(?:size|file)",
        low,
    ):
        return "compress"
    return None


def _is_video_context(text: str, op: str) -> bool:
    low = text.lower()
    if re.search(r"\.(?:mp4|mov|mkv|avi|webm|m4v|flv|wmv|ts|3gp)\b", low):
        return True
    if re.search(r"视频|影片|短片|片段|video|clip|movie|vlog", low):
        return True
    if op == "to_gif" and ("gif" in low or "动图" in low):
        return True
    if op == "extract_audio" and re.search(
        r"音频|声音|audio|mp3|wav|m4a|flac", low
    ):
        return True
    if op == "add_subtitles" and re.search(r"字幕|subtitle|srt", low):
        return True
    if op == "extract_frame" and re.search(
        r"封面|帧|截图|frame|thumbnail|poster|cover", low
    ):
        return True
    return False


def is_video_task(text: str | None) -> bool:
    """快速判断文本是否是视频剪辑任务（供调用方走快路径）。"""
    if not isinstance(text, str) or not text.strip():
        return False
    op = _detect_op(text)
    if op is None:
        return False
    return _is_video_context(text, op)


def _normalize_dirs(workspace_dirs: Any) -> list[Path]:
    if workspace_dirs is None:
        raw: Iterable[Any] = ()
    elif isinstance(workspace_dirs, (str, Path)):
        raw = [workspace_dirs]
    else:
        raw = workspace_dirs
    dirs: list[Path] = []
    for item in raw:
        p = Path(item).expanduser()
        if p not in dirs:
            dirs.append(p)
    return dirs


def _search_dirs(workspace_dirs: Sequence[Path]) -> list[Path]:
    dirs: list[Path] = []
    for d in workspace_dirs:
        if d not in dirs:
            dirs.append(d)
    for name in ("Desktop", "Downloads", "Movies"):
        p = Path.home() / name
        if p not in dirs:
            dirs.append(p)
    return dirs


def _try_resolve_raw(raw: str, dirs: Sequence[Path]) -> str | None:
    raw = raw.strip().strip("'\"“”‘’「」『』`")
    if not raw:
        return None
    p = Path(raw).expanduser()
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(Path.cwd() / p)
        for d in dirs:
            candidates.append(Path(d).expanduser() / p)
        for name in ("Desktop", "Downloads", "Movies"):
            candidates.append(Path.home() / name / p)
        candidates.append(Path.home() / p)
    for c in candidates:
        try:
            if c.is_file():
                return str(c.resolve())
        except OSError:
            continue
    return None


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def _resolve_explicit(raw: str, dirs: Sequence[Path]) -> str | None:
    found = _try_resolve_raw(raw, dirs)
    if found:
        return found
    # 处理中文句子与文件名粘连，如 "把demo.mp4剪成前5秒" -> 逐步剥离前导中文。
    stripped = raw.strip()
    while stripped and _is_cjk(stripped[0]):
        stripped = stripped[1:]
        if not stripped or stripped.startswith("."):
            continue
        found = _try_resolve_raw(stripped, dirs)
        if found:
            return found
    return None


def _extract_paths(
    text: str,
    exts_pattern: str,
    dirs: Sequence[Path],
) -> list[str]:
    """提取并解析文本中的文件路径（支持引号路径、无引号路径、中文粘连）。"""
    quoted_re = re.compile(
        r"""(?:["'“‘「『`])([^"'”’」』`\n]+?\.(?:"""
        + exts_pattern
        + r"""))(?:["”'’」』`])""",
        re.I,
    )
    matches: list[tuple[int, str]] = []
    masked_chars = list(text)
    for m in quoted_re.finditer(text):
        matches.append((m.start(1), m.group(1)))
        for i in range(m.start(), m.end()):
            masked_chars[i] = " "
    masked_text = "".join(masked_chars)

    unquoted_re = re.compile(
        r"((?:~|\.{1,2})?[/\\]?"
        r"(?:[A-Za-z0-9_\-.一-鿿]+[/\\])*"
        r"[A-Za-z0-9_\-.一-鿿]+\.(?:"
        + exts_pattern
        + r"))",
        re.I,
    )
    for m in unquoted_re.finditer(masked_text):
        matches.append((m.start(1), m.group(1)))

    matches.sort(key=lambda item: item[0])
    resolved: list[str] = []
    for _, raw in matches:
        path = _resolve_explicit(raw, dirs)
        if path is None:
            raise VideoEditError(f"找不到文件：{raw}")
        if path not in resolved:
            resolved.append(path)
    return resolved


def _newest_files(
    dirs: Sequence[Path], *, limit: int = 1, exts: set[str] | None = None
) -> list[str]:
    want_exts = exts or VIDEO_EXTS
    items: list[tuple[float, str]] = []
    for d in dirs:
        if not d.is_dir():
            continue
        try:
            children = list(d.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if (
                    child.is_file()
                    and child.suffix.lower() in want_exts
                    and not child.name.startswith(".")
                ):
                    items.append((child.stat().st_mtime, str(child.resolve())))
            except OSError:
                continue
    items.sort(key=lambda item: item[0], reverse=True)
    seen: list[str] = []
    for _, path in items:
        if path not in seen:
            seen.append(path)
        if len(seen) >= limit:
            break
    return seen


def _parse_fps(text: str, default: float = 12.0) -> float:
    # 优先匹配显式赋值形式（fps=8 / fps: 8），避免把 "宽度240" 误当成 "240 fps"。
    cleaned = _mask_paths(text)
    patterns = (
        r"fps\s*(?:=|为|是|:|：)\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:fps|帧每秒|帧/秒)",
        r"每秒\s*(\d+(?:\.\d+)?)\s*帧",
    )
    for pattern in patterns:
        m = re.search(pattern, cleaned, re.I)
        if m:
            value = float(m.group(1))
            if value > 0:
                return value
    return default


def _parse_gif_width(text: str, default: int = 480) -> int:
    cleaned = _mask_paths(text)
    m = re.search(
        r"(?:宽(?:度)?|width)\s*(?:=|为|是|:|：)?\s*(\d+)", cleaned, re.I
    )
    if not m:
        m = re.search(r"(\d+)\s*(?:px|像素)\s*(?:宽|宽度)", cleaned, re.I)
    if not m:
        m = re.search(r"(\d+)\s*(?:px|像素)", cleaned, re.I)
    if m:
        value = int(m.group(1))
        if value > 0:
            return value
    return default


def _parse_resize_dims(text: str) -> tuple[int | None, int | None]:
    cleaned = _mask_paths(text)
    m = re.search(r"(\d{2,5})\s*[x×*]\s*(\d{2,5})", cleaned)
    if m:
        return int(m.group(1)), int(m.group(2))
    mw = re.search(
        r"(?:宽(?:度)?|width)\s*(?:=|为|是|:|：)?\s*(\d{2,5})", cleaned, re.I
    )
    mh = re.search(
        r"(?:高(?:度)?|height)\s*(?:=|为|是|:|：)?\s*(\d{2,5})", cleaned, re.I
    )
    if mw or mh:
        return (
            int(mw.group(1)) if mw else None,
            int(mh.group(1)) if mh else None,
        )
    mp = re.search(r"(\d{3,4})\s*p(?![a-z])", cleaned, re.I)
    if mp:
        return None, int(mp.group(1))
    mpx = re.search(r"(\d{2,5})\s*(?:px|像素)", cleaned, re.I)
    if mpx:
        return int(mpx.group(1)), None
    return None, None


def _parse_speed_factor(text: str) -> float:
    cleaned = _mask_paths(text)
    low = cleaned.lower()
    factor: float | None = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:倍速?|[xX](?![a-zA-Z]))", cleaned)
    if m:
        factor = float(m.group(1))
    else:
        m = re.search(r"([一二两三四五六七八九十半])\s*倍", cleaned)
        if m:
            factor = _CN_NUM[m.group(1)]
    if factor is None and re.search(r"减半|一半", cleaned):
        factor = 0.5
    slowdown = bool(re.search(r"减速|放慢|慢放|slow", low))
    accelerate = bool(re.search(r"加速|加快|快放|fast", low))
    if factor is None:
        factor = 0.5 if slowdown else 2.0 if accelerate else 2.0
    if factor <= 0:
        raise VideoEditError("倍速必须大于 0")
    if slowdown and factor > 1.0:
        factor = 1.0 / factor
    return factor


def _parse_crf(text: str, default: int = 28) -> int:
    cleaned = _mask_paths(text)
    m = re.search(r"crf\s*(?:=|为|是|:|：)?\s*(\d+)", cleaned, re.I)
    if not m:
        m = re.search(r"质量\s*(?:=|为|是|:|：)?\s*(\d+)", cleaned, re.I)
    if m:
        value = int(m.group(1))
        if 0 <= value <= 51:
            return value
    return default


def _parse_frame_at(text: str, default: float = 1.0) -> float:
    m = re.search(_TIME, _mask_paths(text), re.I)
    if m:
        value = _parse_time_value(m.group(0))
        if value is not None and value >= 0:
            return value
    return default


def _friendly_time(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    if float(seconds).is_integer():
        return f"{int(seconds)}秒"
    return f"{seconds:.2f}".rstrip("0").rstrip(".") + "秒"


def parse_video_task(
    text: str, workspace_dirs: Sequence[str | Path] | None = None
) -> dict[str, Any]:
    """把自然语言视频任务解析成可执行计划。

    返回 dict：{"op", "inputs", "input"(单输入时), "output", "params", "summary"}。
    """
    if not isinstance(text, str) or not text.strip():
        raise VideoEditError("任务描述为空")
    op = _detect_op(text)
    if op is None:
        raise VideoEditError("未识别到视频编辑操作")

    ws_dirs = _normalize_dirs(workspace_dirs)
    search_dirs = _search_dirs(ws_dirs)

    # ---- 解析输入文件 -------------------------------------------------
    if op == "concat":
        inputs = _extract_paths(text, _VIDEO_EXT_PATTERN, search_dirs)
        if len(inputs) == 1:
            raise VideoEditError("拼接需要至少两个视频文件")
        if not inputs:
            inputs = _newest_files(search_dirs, limit=2)
            if len(inputs) < 2:
                raise VideoEditError("找不到可拼接的视频文件，请提供两个以上明确路径")
    else:
        inputs = _extract_paths(text, _VIDEO_EXT_PATTERN, search_dirs)
        if len(inputs) > 1:
            inputs = inputs[:1]
        if not inputs:
            inputs = _newest_files(search_dirs, limit=1)
            if not inputs:
                raise VideoEditError(
                    "找不到可处理的视频文件，请提供明确路径或在 Desktop/Downloads/Movies 中放置视频"
                )

    primary = inputs[0]
    params: dict[str, Any] = {}
    summary = ""

    if op == "trim":
        times = _parse_time_params(text)
        params = {
            "start": times["start"],
            "end": times["end"],
            "duration": times["duration"],
        }
        out = default_output_path(primary, "trim")
        if times["duration"] is not None and times["start"] is not None:
            summary = (
                f"裁剪视频 {Path(primary).name}：从 "
                f"{_friendly_time(times['start'])}开始，持续 "
                f"{_friendly_time(times['duration'])}"
            )
        elif times["start"] is not None and times["end"] is not None:
            summary = (
                f"裁剪视频 {Path(primary).name}："
                f"{_friendly_time(times['start'])} 到 "
                f"{_friendly_time(times['end'])}"
            )
        elif times["start"] is not None:
            summary = (
                f"裁剪视频 {Path(primary).name}：从 "
                f"{_friendly_time(times['start'])}开始"
            )
        else:
            summary = f"处理视频 {Path(primary).name}（未指定裁剪时间，保留完整内容）"

    elif op == "concat":
        out = default_output_path(primary, "concat")
        names = " + ".join(Path(p).name for p in inputs)
        summary = f"拼接 {len(inputs)} 个视频：{names}"

    elif op == "extract_audio":
        ext = ".m4a"
        if re.search(r"(?<![a-z])mp3(?![a-z])", text, re.I):
            ext = ".mp3"
        elif re.search(r"(?<![a-z])wav(?![a-z])", text, re.I):
            ext = ".wav"
        elif re.search(r"(?<![a-z])flac(?![a-z])", text, re.I):
            ext = ".flac"
        out = default_output_path(primary, "extract_audio", ext=ext)
        summary = f"提取音频：{Path(primary).name} -> {out.name}"

    elif op == "to_gif":
        fps = _parse_fps(text, 12.0)
        width = _parse_gif_width(text, 480)
        times = _parse_time_params(text)
        start = times["start"]
        duration = times["duration"]
        if duration is None and times["end"] is not None:
            duration = times["end"] - (start or 0.0)
            if duration <= 0:
                raise VideoEditError("GIF 时长必须大于 0")
        params = {
            "fps": fps,
            "width": width,
            "start": start,
            "duration": duration,
        }
        out = default_output_path(primary, "to_gif")
        summary = (
            f"视频转 GIF：{Path(primary).name}（{_fmt_num(fps)}fps，宽 {width}px）"
        )

    elif op == "compress":
        crf = _parse_crf(text, 28)
        params = {"crf": crf}
        out = default_output_path(primary, "compress")
        summary = f"压缩视频：{Path(primary).name}（CRF {crf}）"

    elif op == "resize":
        width, height = _parse_resize_dims(text)
        if width is None and height is None:
            raise VideoEditError("未识别到目标分辨率（例如 1280x720、宽 1280、720p）")
        params = {"width": width, "height": height}
        out = default_output_path(primary, "resize")
        if width is not None and height is not None:
            dims = f"{width}x{height}"
        elif width is not None:
            dims = f"宽 {width}"
        else:
            dims = f"高 {height}"
        summary = f"调整分辨率：{Path(primary).name} -> {dims}"

    elif op == "add_subtitles":
        srt_candidates = _extract_paths(text, _SRT_EXT_PATTERN, search_dirs)
        if srt_candidates:
            srt_path = srt_candidates[0]
        else:
            candidate_dirs: list[Path] = [Path(primary).parent, *search_dirs]
            found = _newest_files(
                candidate_dirs, limit=1, exts={".srt", ".ass", ".ssa", ".vtt"}
            )
            if not found:
                raise VideoEditError("找不到字幕文件（.srt），请在任务中提供字幕路径")
            srt_path = found[0]
        params = {"srt_path": srt_path}
        out = default_output_path(primary, "add_subtitles")
        summary = f"添加字幕：{Path(primary).name} + {Path(srt_path).name}"

    elif op == "extract_frame":
        at = _parse_frame_at(text, 1.0)
        ext = ".jpg" if re.search(r"jpe?g|jpg", text, re.I) else ".png"
        params = {"at": at}
        out = default_output_path(primary, "extract_frame", ext=ext)
        summary = (
            f"截取视频帧：{Path(primary).name} @ {_friendly_time(at)}"
        )

    elif op == "speed":
        factor = _parse_speed_factor(text)
        params = {"factor": factor}
        out = default_output_path(primary, "speed")
        kind = "加速" if factor > 1 else "减速" if factor < 1 else "保持原速"
        summary = (
            f"{kind}视频：{Path(primary).name}（{_fmt_num(factor)}x）"
        )

    else:  # pragma: no cover - _detect_op 已限制范围
        raise VideoEditError(f"不支持的操作：{op}")

    out = Path(out)
    if any(_same_path(out, Path(p)) for p in inputs):
        out = default_output_path(primary, op, ext=out.suffix)

    plan: dict[str, Any] = {
        "op": op,
        "inputs": [str(p) for p in inputs],
        "output": str(out),
        "params": params,
        "summary": summary,
    }
    if len(inputs) == 1:
        plan["input"] = str(primary)
    return plan


# ---------------------------------------------------------------------------
# 执行计划
# ---------------------------------------------------------------------------


def run_video_plan(plan: dict[str, Any]) -> str:
    """执行 parse_video_task 生成的计划，返回输出文件路径。"""
    if not isinstance(plan, dict):
        raise VideoEditError("执行计划必须是 dict")
    op = plan.get("op")
    output = plan.get("output")
    if not op or not output:
        raise VideoEditError("执行计划缺少 op 或 output")
    params = dict(plan.get("params") or {})

    raw_inputs = plan.get("inputs")
    if raw_inputs is None:
        single = plan.get("input")
        raw_inputs = [single] if single else []
    inputs = [str(Path(p).expanduser()) for p in raw_inputs if p]
    if not inputs and op != "concat":
        raise VideoEditError(f"操作 {op} 需要输入文件")
    if not inputs:
        raise VideoEditError("操作 concat 需要输入文件")

    if op == "trim":
        return trim(
            inputs[0],
            output,
            start=params.get("start"),
            end=params.get("end"),
            duration=params.get("duration"),
        )
    if op == "concat":
        return concat(inputs, output)
    if op == "extract_audio":
        return extract_audio(inputs[0], output)
    if op == "to_gif":
        return to_gif(
            inputs[0],
            output,
            fps=params.get("fps", 12),
            width=params.get("width", 480),
            start=params.get("start"),
            duration=params.get("duration"),
        )
    if op == "compress":
        return compress(inputs[0], output, crf=params.get("crf", 28))
    if op == "resize":
        return resize(
            inputs[0],
            output,
            width=params.get("width"),
            height=params.get("height"),
        )
    if op == "add_subtitles":
        srt_path = params.get("srt_path") or params.get("srt")
        if not srt_path:
            raise VideoEditError("add_subtitles 缺少 srt_path")
        return add_subtitles(inputs[0], output, srt_path)
    if op == "extract_frame":
        return extract_frame(inputs[0], output, at=params.get("at", 1.0))
    if op == "speed":
        factor = params.get("factor")
        if factor is None:
            raise VideoEditError("speed 缺少 factor")
        return speed(inputs[0], output, factor=factor)
    raise VideoEditError(f"不支持的操作：{op}")


def execute_video_task(
    text: str, workspace_dirs: Sequence[str | Path] | None = None
) -> dict[str, Any] | None:
    """自然语言视频任务一站式入口：解析 -> 执行 -> 返回结果。

    非视频任务返回 None；执行失败返回 {"ok": False, "output": None, "summary", "error"}。
    """
    if not is_video_task(text):
        return None
    plan: dict[str, Any] | None = None
    try:
        plan = parse_video_task(text, workspace_dirs)
        output = run_video_plan(plan)
    except VideoEditError as exc:
        result: dict[str, Any] = {
            "ok": False,
            "output": None,
            "summary": f"视频处理失败：{exc}",
            "error": str(exc),
        }
        if plan is not None:
            result["plan"] = plan
        return result
    except OSError as exc:
        return {
            "ok": False,
            "output": None,
            "summary": f"视频处理失败：{exc}",
            "error": str(exc),
        }
    return {
        "ok": True,
        "output": output,
        "summary": plan["summary"],
        "plan": plan,
    }
