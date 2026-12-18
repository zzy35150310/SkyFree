#!/usr/bin/env python3
"""Check macOS TCC permissions via ``thunder-agentd`` and print guidance.

Usage:
    uv run python scripts/permissions_check.py [--bin PATH] [--request]

Exit code: 0 if all required permissions are granted, 1 if any are missing,
2 if the daemon could not be queried.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.adapters.macos_exec import (  # noqa: E402
    MacOSDaemonClient,
    MacOSExecError,
    PERMISSION_HINTS,
    resolve_daemon_binary,
)

ORDER = [
    ("screen_recording", "屏幕录制", True),
    ("accessibility", "辅助功能", True),
    ("post_events", "发送事件", True),
    ("input_monitoring", "输入监控", True),
    ("microphone", "麦克风", False),
]


def _format_status(value: str) -> str:
    return {"granted": "已授权", "denied": "未授权", "not_determined": "未决定"}.get(value, value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查 Thunder Agent 的 macOS 权限状态")
    parser.add_argument("--bin", dest="binary", default=None, help="thunder-agentd 可执行文件路径")
    parser.add_argument("--timeout", type=float, default=5.0, help="RPC 超时秒数")
    parser.add_argument("--request", action="store_true", help="向系统发起权限申请提示")
    parser.add_argument("--json", action="store_true", help="仅输出原始 JSON")
    args = parser.parse_args(argv)

    try:
        binary = resolve_daemon_binary(args.binary)
        client = MacOSDaemonClient(binary, timeout_s=args.timeout)
        try:
            snapshot: dict[str, Any] = client.request(
                "permissions", {"request": bool(args.request)}
            )
        finally:
            client.close()
    except MacOSExecError as exc:
        print(f"无法获取权限状态：{exc.code}: {exc.message}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    else:
        print(f"thunder-agentd: {binary}")
        print("macOS 权限状态：")
        for key, name, _required in ORDER:
            value = str(snapshot.get(key, "unknown"))
            mark = "✓" if value == "granted" else "✗"
            print(f"  {mark} {name} ({key}): {value} ({_format_status(value)})")

        missing_required = [
            key for key, _name, required in ORDER if required and snapshot.get(key) != "granted"
        ]
        missing_optional = [
            key for key, _name, required in ORDER if not required and snapshot.get(key) != "granted"
        ]
        if missing_required or missing_optional:
            print("\n未就绪项与引导：")
            for key in missing_required + missing_optional:
                info = PERMISSION_HINTS.get(key, {})
                label = "必需" if key in missing_required else "可选"
                print(f"- [{label}] {info.get('name', key)} ({key})")
                print(f"  路径: {info.get('hint', '')}")
                print(f'  命令: open "{info.get("url", "")}"')
        if missing_required:
            print(f"\n结果：{len(missing_required)} 项必需权限未就绪（退出码 1）")
        else:
            print("\n结果：全部必需权限已就绪（退出码 0）")

    required_keys = [key for key, _name, required in ORDER if required]
    return 0 if all(snapshot.get(key) == "granted" for key in required_keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
