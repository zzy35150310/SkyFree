#!/usr/bin/env python3
"""SkyFree 本地视频剪辑 CLI。

用法示例：
    uv run python scripts/video_edit.py --task '把 demo.mp4 剪成前 5 秒'
    uv run python scripts/video_edit.py --op trim --input demo.mp4 --start 0 --duration 5
    uv run python scripts/video_edit.py --op to_gif --input demo.mp4 --fps 12 --width 480
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.skills.video_edit import (  # noqa: E402
    OPS,
    VideoEditError,
    default_output_path,
    execute_video_task,
    run_video_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SkyFree 本地视频剪辑（基于 ffmpeg/ffprobe）"
    )
    parser.add_argument(
        "--task",
        "-t",
        help="自然语言任务，例如：把 demo.mp4 剪成前 5 秒 / 把 a.mp4 和 b.mp4 拼接",
    )
    parser.add_argument("--op", choices=sorted(OPS), help="显式指定操作")
    parser.add_argument(
        "--input",
        "-i",
        action="append",
        default=[],
        help="输入文件（concat 可重复传多个）",
    )
    parser.add_argument("--output", "-o", help="输出文件路径（默认按操作加后缀）")
    parser.add_argument("--start", type=float, help="起始时间（秒）")
    parser.add_argument("--end", type=float, help="结束时间（秒）")
    parser.add_argument("--duration", type=float, help="持续时长（秒）")
    parser.add_argument("--fps", type=float, help="GIF 帧率（默认 12）")
    parser.add_argument("--width", type=int, help="宽度（gif/resize）")
    parser.add_argument("--height", type=int, help="高度（resize）")
    parser.add_argument("--crf", type=int, help="压缩 CRF（默认 28）")
    parser.add_argument("--at", type=float, help="截帧时间点（秒，默认 1.0）")
    parser.add_argument("--factor", type=float, help="变速倍率")
    parser.add_argument("--srt", "--subtitle", dest="srt", help="字幕文件路径")
    parser.add_argument(
        "--workspace",
        action="append",
        default=[],
        help="工作目录（用于未显式给出路径时查找最新视频）",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    return parser


def _build_plan_from_args(args: argparse.Namespace) -> dict:
    if not args.input:
        raise VideoEditError("请通过 --input 指定输入文件")
    inputs = [str(Path(p).expanduser()) for p in args.input]
    primary = inputs[0]
    op = args.op
    params: dict = {}
    summary = ""

    if op == "trim":
        params = {
            "start": args.start,
            "end": args.end,
            "duration": args.duration,
        }
        summary = f"裁剪视频：{Path(primary).name}"
    elif op == "concat":
        if len(inputs) < 2:
            raise VideoEditError("拼接需要至少两个 --input")
        summary = f"拼接 {len(inputs)} 个视频"
    elif op == "extract_audio":
        summary = f"提取音频：{Path(primary).name}"
    elif op == "to_gif":
        start = args.start
        duration = args.duration
        if duration is None and args.end is not None:
            duration = args.end - (start or 0.0)
        params = {
            "fps": args.fps if args.fps is not None else 12,
            "width": args.width if args.width is not None else 480,
            "start": start,
            "duration": duration,
        }
        summary = f"视频转 GIF：{Path(primary).name}"
    elif op == "compress":
        params = {"crf": args.crf if args.crf is not None else 28}
        summary = f"压缩视频：{Path(primary).name}"
    elif op == "resize":
        params = {"width": args.width, "height": args.height}
        summary = f"调整分辨率：{Path(primary).name}"
    elif op == "add_subtitles":
        if not args.srt:
            raise VideoEditError("add_subtitles 需要 --srt 指定字幕文件")
        params = {"srt_path": args.srt}
        summary = f"添加字幕：{Path(primary).name}"
    elif op == "extract_frame":
        params = {"at": args.at if args.at is not None else 1.0}
        summary = f"截取视频帧：{Path(primary).name}"
    elif op == "speed":
        if args.factor is None:
            raise VideoEditError("speed 需要 --factor 指定倍率")
        params = {"factor": args.factor}
        summary = f"变速视频：{Path(primary).name}（{args.factor}x）"
    else:  # pragma: no cover
        raise VideoEditError(f"不支持的操作：{op}")

    output = args.output or str(default_output_path(primary, op))
    plan = {
        "op": op,
        "inputs": inputs,
        "output": output,
        "params": params,
        "summary": summary,
    }
    if len(inputs) == 1:
        plan["input"] = primary
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.task:
            result = execute_video_task(args.task, workspace_dirs=args.workspace or None)
            if result is None:
                print("未识别为视频剪辑任务。", file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            elif result.get("ok"):
                print(f"完成：{result['summary']}\n输出：{result['output']}")
            else:
                print(f"失败：{result['summary']}", file=sys.stderr)
            return 0 if result.get("ok") else 1

        if not args.op:
            parser.print_help()
            return 2

        plan = _build_plan_from_args(args)
        output = run_video_plan(plan)
        result = {"ok": True, "output": output, "summary": plan["summary"], "plan": plan}
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"完成：{plan['summary']}\n输出：{output}")
        return 0
    except VideoEditError as exc:
        if args.json:
            print(
                json.dumps(
                    {"ok": False, "output": None, "summary": str(exc), "error": str(exc)},
                    ensure_ascii=False,
                )
            )
        else:
            print(f"失败：{exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        if args.json:
            print(
                json.dumps(
                    {"ok": False, "output": None, "summary": str(exc), "error": str(exc)},
                    ensure_ascii=False,
                )
            )
        else:
            print(f"失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
