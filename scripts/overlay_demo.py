#!/usr/bin/env python3
"""One-command screen overlay demo: box + arrow + label for 3 seconds.

Run from repo root:
    uv run python scripts/overlay_demo.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.overlay import OverlayClient, OverlayError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Thunder Agent screen overlay demo")
    parser.add_argument("--duration-ms", type=int, default=3000)
    parser.add_argument("--binary", default=None)
    args = parser.parse_args(argv)

    print("=== Thunder Agent overlay demo (thunder-agentd overlay) ===")
    try:
        client = OverlayClient(binary=args.binary)
    except OverlayError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            "提示: 请先构建 daemon `swift build --package-path native`，"
            "或设置 THUNDER_AGENTD_BIN 指向 thunder-agentd。",
            file=sys.stderr,
        )
        return 2

    try:
        items = [
            client.box(160, 140, 420, 180, label="点击这里"),
            client.arrow(760, 420, 580, 320),
            client.label(160, 100, "第一步：打开设置"),
        ]
        try:
            result = client.show_annotations(items, duration_ms=args.duration_ms)
        except OverlayError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"shown: {result} (auto dismiss in {args.duration_ms} ms)")
        time.sleep(max(0, args.duration_ms) / 1000.0 + 0.2)
        print("overlay should now be gone")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
