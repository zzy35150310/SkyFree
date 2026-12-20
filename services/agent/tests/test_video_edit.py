"""video_edit 技能测试：用 ffmpeg 生成 3 秒小测试视频，覆盖核心操作与解析。"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from services.agent.skills.video_edit import (
    VideoEditError,
    add_subtitles,
    compress,
    concat,
    default_output_path,
    execute_video_task,
    extract_audio,
    extract_frame,
    ffprobe_metadata,
    is_video_task,
    parse_video_task,
    resize,
    run_video_plan,
    speed,
    to_gif,
    trim,
)

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory) -> Path:
    """生成 3 秒 160x120 带音频的测试视频。"""
    if not Path(FFMPEG).exists():
        pytest.skip("ffmpeg 不可用")
    folder = tmp_path_factory.mktemp("video_samples")
    out = folder / "sample.mp4"
    cmd = [
        FFMPEG,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=160x120:rate=15",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-800:]
    assert out.exists() and out.stat().st_size > 0
    return out


def test_ffprobe_metadata(sample_video):
    meta = ffprobe_metadata(sample_video)
    assert meta["width"] == 160
    assert meta["height"] == 120
    assert meta["fps"] == pytest.approx(15.0, abs=0.5)
    assert meta["duration"] == pytest.approx(3.0, abs=0.4)
    assert meta["has_audio"] is True


def test_trim(sample_video, tmp_path):
    out = tmp_path / "trimmed.mp4"
    result = trim(sample_video, out, start=0.5, duration=1.0)
    assert Path(result) == out.resolve()
    assert out.exists() and out.stat().st_size > 0
    meta = ffprobe_metadata(out)
    assert meta["duration"] == pytest.approx(1.0, abs=0.35)

    # end 形式：1s ~ 2s
    out2 = tmp_path / "trimmed_end.mp4"
    trim(sample_video, out2, start=1.0, end=2.0)
    assert ffprobe_metadata(out2)["duration"] == pytest.approx(1.0, abs=0.35)


def test_concat(sample_video, tmp_path):
    out = tmp_path / "joined.mp4"
    result = concat([sample_video, sample_video], out)
    assert Path(result) == out.resolve()
    meta = ffprobe_metadata(out)
    assert meta["duration"] == pytest.approx(6.0, abs=0.8)
    assert meta["width"] == 160
    assert meta["height"] == 120
    assert meta["has_audio"] is True


def test_to_gif(sample_video, tmp_path):
    out = tmp_path / "anim.gif"
    result = to_gif(sample_video, out, fps=10, width=80, start=0, duration=1)
    assert Path(result) == out.resolve()
    assert out.exists() and out.stat().st_size > 500
    meta = ffprobe_metadata(out)
    assert meta["width"] == 80
    assert meta["duration"] == pytest.approx(1.0, abs=0.35)


def test_extract_audio(sample_video, tmp_path):
    out = tmp_path / "audio.m4a"
    result = extract_audio(sample_video, out)
    assert Path(result) == out.resolve()
    assert out.exists() and out.stat().st_size > 0
    meta = ffprobe_metadata(out)
    assert meta["has_audio"] is True
    assert meta["width"] is None
    assert meta["duration"] == pytest.approx(3.0, abs=0.4)


def test_resize(sample_video, tmp_path):
    out = tmp_path / "small.mp4"
    result = resize(sample_video, out, width=80)
    assert Path(result) == out.resolve()
    meta = ffprobe_metadata(out)
    assert meta["width"] == 80
    assert meta["height"] == 60


def test_compress_speed_and_frame(sample_video, tmp_path):
    compressed = tmp_path / "compressed.mp4"
    compress(sample_video, compressed, crf=32)
    assert compressed.exists() and compressed.stat().st_size > 0

    fast = tmp_path / "fast.mp4"
    speed(sample_video, fast, factor=2.0)
    assert ffprobe_metadata(fast)["duration"] == pytest.approx(1.5, abs=0.4)

    frame = tmp_path / "cover.png"
    extract_frame(sample_video, frame, at=0.5)
    assert frame.exists() and frame.stat().st_size > 0

    # 加字幕：烧录成功或降级为软字幕轨，输出都应有效
    srt = tmp_path / "sub.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    sub_out = tmp_path / "subtitled.mp4"
    result = add_subtitles(sample_video, sub_out, srt)
    assert Path(result) == sub_out.resolve()
    assert sub_out.exists() and sub_out.stat().st_size > 0
    assert ffprobe_metadata(sub_out)["has_audio"] is True


def test_parse_trim_variants(sample_video, tmp_path):
    plan = parse_video_task(f"把 {sample_video} 剪成前 5 秒")
    assert plan["op"] == "trim"
    assert plan["input"] == str(sample_video.resolve())
    assert plan["inputs"] == [str(sample_video.resolve())]
    assert plan["params"]["start"] == 0.0
    assert plan["params"]["duration"] == 5.0
    assert plan["output"].endswith("sample_trim.mp4")
    assert plan["output"] != str(sample_video.resolve())
    assert "summary" in plan and plan["summary"]

    plan_range = parse_video_task(f"把 {sample_video} 从5秒到15秒裁剪")
    assert plan_range["params"]["start"] == 5.0
    assert plan_range["params"]["end"] == 15.0

    plan_range2 = parse_video_task(f"把 {sample_video} 10秒到20秒")
    assert plan_range2["params"]["start"] == 10.0
    assert plan_range2["params"]["end"] == 20.0

    plan_composite = parse_video_task(f"把 {sample_video} 剪成 1分30秒")
    assert plan_composite["params"]["duration"] == 90.0

    plan_colon = parse_video_task(f"把 {sample_video} 剪成 0:10")
    assert plan_colon["params"]["duration"] == 10.0

    plan_drop = parse_video_task(f"把 {sample_video} 剪掉前5秒")
    assert plan_drop["params"]["start"] == 5.0
    assert plan_drop["params"]["duration"] is None


def test_parse_other_ops(sample_video, tmp_path):
    # 拼接
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"placeholder")
    b.write_bytes(b"placeholder")
    plan_concat = parse_video_task(f"把 {a} 和 {b} 拼接起来")
    assert plan_concat["op"] == "concat"
    assert plan_concat["inputs"] == [str(a.resolve()), str(b.resolve())]
    assert plan_concat["output"].endswith("a_concat.mp4")

    # GIF
    plan_gif = parse_video_task(f"把 {sample_video} 转成 gif 宽度240 fps=8 前2秒")
    assert plan_gif["op"] == "to_gif"
    assert plan_gif["params"]["fps"] == 8.0
    assert plan_gif["params"]["width"] == 240
    assert plan_gif["params"]["duration"] == 2.0
    assert plan_gif["output"].endswith(".gif")

    # 提取音频
    plan_audio = parse_video_task(f"从 {sample_video} 提取音频 转成mp3")
    assert plan_audio["op"] == "extract_audio"
    assert plan_audio["output"].endswith(".mp3")
    assert plan_audio["input"] == str(sample_video.resolve())

    # 压缩
    plan_compress = parse_video_task(f"把 {sample_video} 压缩一下 crf 30")
    assert plan_compress["op"] == "compress"
    assert plan_compress["params"]["crf"] == 30

    # 调整分辨率
    plan_resize = parse_video_task(f"把 {sample_video} 调整分辨率到 1280x720")
    assert plan_resize["op"] == "resize"
    assert plan_resize["params"] == {"width": 1280, "height": 720}

    # 加速/减速
    plan_speed = parse_video_task(f"把 {sample_video} 加速2倍")
    assert plan_speed["op"] == "speed"
    assert plan_speed["params"]["factor"] == pytest.approx(2.0)

    plan_slow = parse_video_task(f"把 {sample_video} 减速到 0.5 倍")
    assert plan_slow["op"] == "speed"
    assert plan_slow["params"]["factor"] == pytest.approx(0.5)

    # 截封面
    plan_frame = parse_video_task(f"把 {sample_video} 截封面 第2秒")
    assert plan_frame["op"] == "extract_frame"
    assert plan_frame["params"]["at"] == pytest.approx(2.0)
    assert plan_frame["output"].endswith(".png")

    # 加字幕
    srt = tmp_path / "sub.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8"
    )
    plan_sub = parse_video_task(f"给 {sample_video} 加字幕 {srt}")
    assert plan_sub["op"] == "add_subtitles"
    assert plan_sub["params"]["srt_path"] == str(srt.resolve())


def test_parse_quoted_path_with_space_and_newest_video(tmp_path):
    spaced = tmp_path / "我的 视频.mp4"
    spaced.write_bytes(b"placeholder")
    plan = parse_video_task(f'把 "{spaced}" 剪成前3秒')
    assert plan["input"] == str(spaced.resolve())

    # 无显式路径：从 workspace 目录选最新的视频
    old = tmp_path / "old.mp4"
    new = tmp_path / "new.mp4"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    now = time.time()
    os.utime(old, (now - 100, now - 100))
    os.utime(new, (now + 100, now + 100))
    plan_newest = parse_video_task(
        "把最新的视频剪成前2秒", workspace_dirs=[str(tmp_path)]
    )
    assert plan_newest["input"] == str(new.resolve())


def test_is_video_task():
    assert is_video_task("把 demo.mp4 剪成前 5 秒") is True
    assert is_video_task("把桌面上的视频转成 gif") is True
    assert is_video_task("给视频加字幕") is True
    assert is_video_task("你好，帮我写一段自我介绍") is False
    assert is_video_task("剪映怎么导出视频") is False
    assert is_video_task("") is False


def test_execute_video_task(sample_video, tmp_path):
    src = tmp_path / "input.mp4"
    shutil.copyfile(sample_video, src)

    result = execute_video_task(f"把 {src} 剪成前 1 秒")
    assert result is not None
    assert result["ok"] is True
    assert result["output"]
    out = Path(result["output"])
    assert out.exists() and out != src
    assert ffprobe_metadata(out)["duration"] == pytest.approx(1.0, abs=0.4)
    assert result["summary"]

    assert execute_video_task("今天天气怎么样") is None

    # 单步执行计划
    plan = parse_video_task(f"把 {src} 压缩一下 crf 30")
    plan["output"] = str(tmp_path / "from_plan.mp4")
    out2 = run_video_plan(plan)
    assert Path(out2).exists()


def test_missing_input_and_errors(sample_video, tmp_path):
    missing = tmp_path / "not_here.mp4"
    out = tmp_path / "out.mp4"

    with pytest.raises(VideoEditError):
        ffprobe_metadata(missing)
    with pytest.raises(VideoEditError):
        trim(missing, out)
    with pytest.raises(VideoEditError):
        extract_audio(missing, tmp_path / "a.m4a")
    with pytest.raises(VideoEditError):
        concat([sample_video, missing], out)
    with pytest.raises(VideoEditError):
        parse_video_task(f"把 {missing} 剪成前5秒")

    # 避免覆盖输入
    with pytest.raises(VideoEditError):
        trim(sample_video, sample_video, duration=1)

    # execute 对缺失文件返回 ok=False 而不是抛异常
    result = execute_video_task(f"把 {missing} 剪成前5秒")
    assert result is not None
    assert result["ok"] is False
    assert result["output"] is None
    assert "找不到" in result["summary"]

    # 默认输出路径不与输入同名
    assert default_output_path(sample_video, "trim") != sample_video
