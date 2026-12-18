#!/usr/bin/env python3
"""One-command real-screen demo: native daemon capture -> diff -> FIM report.

Run from repo root:
    uv run python scripts/realscreen_demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.adapters.base import BackendError  # noqa: E402
from services.agent.adapters.macos import (  # noqa: E402
    MacOSBackendError,
    MacOSScreenBackend,
    find_agentd_binary,
    query_permissions,
)
from training.realscreen import RealscreenError, run_pipeline  # noqa: E402


def _print_permission_help(message: str) -> None:
    print("ERROR: 无法进行真实屏幕采集。", file=sys.stderr)
    print(f"原因: {message}", file=sys.stderr)
    print(
        "处理方式: 打开 系统设置 -> 隐私与安全性 -> 屏幕录制，"
        "为运行 thunder-agentd 的终端/宿主应用开启权限并重启该应用。",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real screen capture demo (native daemon)")
    parser.add_argument("--display", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--out-dir", default=str(ROOT / "logs" / "realscreen"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--binary", default=None)
    args = parser.parse_args(argv)

    print("=== Thunder Agent real-screen demo (thunder-agentd capture) ===")
    binary = find_agentd_binary(args.binary)
    if binary is None:
        print(
            "ERROR: 未找到 thunder-agentd。请先构建: `swift build --package-path native`，"
            "或通过 THUNDER_AGENTD_BIN 指定路径。",
            file=sys.stderr,
        )
        return 2
    print(f"daemon binary: {binary}")

    try:
        perms = query_permissions(binary)
    except BackendError as exc:
        print(f"ERROR: daemon 无法响应 permissions: {exc}", file=sys.stderr)
        return 2
    print(f"permissions: {json.dumps(perms, ensure_ascii=False)}")
    screen_perm = str(perms.get("screen_recording", "unknown"))
    if screen_perm != "granted":
        _print_permission_help(f"screen_recording={screen_perm}")
        return 2

    backend: MacOSScreenBackend | None = None
    try:
        backend = MacOSScreenBackend(
            binary=binary,
            display=args.display,
            save_path=Path(args.out_dir) / "frame_saved.png",
        )
        report = run_pipeline(
            backend=backend,
            interval_s=args.interval,
            out_dir=args.out_dir,
            checkpoint=args.checkpoint,
            stub=args.stub,
        )
    except MacOSBackendError as exc:
        message = str(exc)
        if "permission" in message.lower() or "denied" in message.lower():
            _print_permission_help(message)
            return 2
        print(f"ERROR: {message}", file=sys.stderr)
        return 1
    except (RealscreenError, BackendError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.close()

    report_path = Path(args.out_dir) / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)

    print("\n=== Real-screen pipeline report ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nreport written: {report_path}")
    print(
        f"frames={len(report['frames'])} "
        f"size={report['frames'][0]['width']}x{report['frames'][0]['height']} "
        f"changed={report['diff']['changed']} regions={len(report['diff']['regions'])} "
        f"intent={report['fim']['result']['intent']} "
        f"total_ms={report['timings_ms']['total_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
