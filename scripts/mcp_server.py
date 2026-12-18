#!/usr/bin/env python3
"""Entry point: run the thunder-agent MCP stdio server.

Usage:
    uv run python scripts/mcp_server.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.agent.mcp_server import serve  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(serve())
