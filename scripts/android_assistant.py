#!/usr/bin/env python3
"""入口：启动 SkyFree 安卓助手（PWA 移动端）本地服务。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.mobile.server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())