#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup_dev] 未找到 uv，正在安装..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup_dev] uv 安装失败，请手动安装后重试。" >&2
    exit 1
fi

if [ ! -d .venv ]; then
    echo "[setup_dev] 创建虚拟环境 .venv ..."
    uv venv
fi

echo "[setup_dev] 安装 Python 依赖..."
uv sync

echo "[setup_dev] 运行测试..."
uv run pytest
