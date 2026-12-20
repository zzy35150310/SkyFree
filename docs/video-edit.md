# 本地视频剪辑技能（video_edit）

`services/agent/skills/video_edit.py` 用本机 `ffmpeg` / `ffprobe` 完成常见视频处理，不依赖云服务。
CLI 入口在 `scripts/video_edit.py`。

## 依赖

- `ffmpeg`、`ffprobe`（macOS：`brew install ffmpeg`）
- 默认从 `PATH` 查找，也会回退到 `/opt/homebrew/bin`、`/usr/local/bin`、`/usr/bin`
- 可通过环境变量 `FFMPEG_BIN` / `FFPROBE_BIN` 指定二进制路径

## 命令行用法

自然语言模式（推荐）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
uv run python scripts/video_edit.py --task '把 demo.mp4 剪成前 5 秒'
uv run python scripts/video_edit.py --task '把桌面最新的视频转成 gif 前3秒 宽320'
uv run python scripts/video_edit.py --task '把 a.mp4 和 b.mp4 拼接'
uv run python scripts/video_edit.py --task '提取 demo.mp4 的音频 转成mp3'
```

显式操作模式：

```bash
# 裁剪（start/end 或 start/duration）
uv run python scripts/video_edit.py --op trim --input demo.mp4 --start 0 --duration 5

# 拼接
uv run python scripts/video_edit.py --op concat --input a.mp4 --input b.mp4

# 提取音频
uv run python scripts/video_edit.py --op extract_audio --input demo.mp4 -o demo_audio.m4a

# 转 GIF
uv run python scripts/video_edit.py --op to_gif --input demo.mp4 --fps 12 --width 480 --duration 3

# 压缩（CRF 越大体积越小）
uv run python scripts/video_edit.py --op compress --input demo.mp4 --crf 28

# 调整分辨率
uv run python scripts/video_edit.py --op resize --input demo.mp4 --width 1280 --height 720

# 加字幕（优先烧录；ffmpeg 缺 libass 时自动降级为软字幕轨）
uv run python scripts/video_edit.py --op add_subtitles --input demo.mp4 --srt demo.srt

# 截帧
uv run python scripts/video_edit.py --op extract_frame --input demo.mp4 --at 1.0 -o cover.png

# 变速（>1 加速，<1 减速）
uv run python scripts/video_edit.py --op speed --input demo.mp4 --factor 2
```

加 `--json` 可输出结构化结果；失败时退出码为 1，未识别为视频任务时退出码为 2。

## 支持的原子操作

| 函数 | 说明 |
|---|---|
| `ffprobe_metadata(path)` | 读取 `duration / width / height / fps / has_audio` |
| `trim(input, output, start=None, end=None, duration=None)` | 裁剪片段 |
| `concat(inputs, output)` | 拼接多个视频（自动统一分辨率/帧率/音频） |
| `extract_audio(input, output)` | 提取音频（按扩展名选编码：m4a/mp3/wav/flac） |
| `to_gif(input, output, fps=12, width=480, start=None, duration=None)` | 转 GIF（调色板优化） |
| `compress(input, output, crf=28)` | H.264 压缩 |
| `resize(input, output, width=None, height=None)` | 调整分辨率（只给一边时等比缩放） |
| `add_subtitles(input, output, srt_path)` | 加字幕（烧录优先，缺 libass 时软字幕封装） |
| `extract_frame(input, output, at=1.0)` | 指定时间点截一帧 |
| `speed(input, output, factor)` | 变速（音画同步） |

所有操作返回输出文件绝对路径；失败抛 `VideoEditError`，消息中包含 ffmpeg stderr 尾部。

## 自然语言解析

`parse_video_task(text, workspace_dirs)` 返回计划字典：

```python
{
    "op": "trim",
    "inputs": ["/abs/path/demo.mp4"],
    "input": "/abs/path/demo.mp4",   # 单输入时附带
    "output": "/abs/path/demo_trim.mp4",
    "params": {"start": 0.0, "end": None, "duration": 5.0},
    "summary": "裁剪视频 demo.mp4：从 0秒开始，持续 5秒",
}
```

- 关键词识别：剪/裁剪/截取/trim、拼接/合并/concat、提取音频/extract audio、gif、压缩/compress、加字幕/subtitle、截封面/frame、加速/减速/speed、分辨率/resize。
- 输入文件解析顺序：显式路径（支持引号包裹带空格的路径）→ `workspace_dirs` 与 `~/Desktop`、`~/Downloads`、`~/Movies` 中最新的视频。
- 时间格式：`10秒`、`0:10`、`1分30秒`、`从5秒到15秒`、`前10秒`、`10秒到20秒`、`剪掉前5秒` 等。
- 默认输出与原视频同目录并加后缀（`_trim.mp4`、`_concat.mp4`、`_audio.m4a`、`_gif.gif`、`_compressed.mp4`、`_resized.mp4`、`_subtitled.mp4`、`_frame.png`、`_speed.mp4`），不会覆盖输入文件。

## Python 调用

```python
from services.agent.skills.video_edit import (
    execute_video_task,
    is_video_task,
    parse_video_task,
    run_video_plan,
)

if is_video_task("把 demo.mp4 剪成前 5 秒"):
    result = execute_video_task("把 demo.mp4 剪成前 5 秒", workspace_dirs=["/path/to/workspace"])
    # result = {"ok": True, "output": ".../demo_trim.mp4", "summary": "...", "plan": {...}}
    # 非视频任务返回 None；失败返回 {"ok": False, "output": None, "summary": "...", "error": "..."}

# 也可以分两步：解析 -> 执行
plan = parse_video_task("把 demo.mp4 转成 gif 宽度320", workspace_dirs=None)
output_path = run_video_plan(plan)
```

## 测试

```bash
cd /Users/zzy/Desktop/code/thunder-agent
uv run pytest services/agent/tests/test_video_edit.py -q
```

测试会用 `ffmpeg` 现场生成一个 3 秒、160x120、带音频的小视频，再验证裁剪、拼接、GIF、提取音频、缩放、解析、执行与错误处理。
