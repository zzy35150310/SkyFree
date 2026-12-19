"""Local credential loading for SkyFree / thunder-agent.

Priority:
  1. environment variable ``DEEPSEEK_API_KEY``
  2. ``~/Library/Application Support/SkyFree/config.json`` (``deepseek_api_key``)
  3. ``~/.config/skyfree/config.json`` (``deepseek_api_key``)
  4. repo ``.env`` (``DEEPSEEK_API_KEY=...``)

Secrets are never committed to git; config files are written with 0600.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CONFIG_DIRS = (
    Path.home() / "Library" / "Application Support" / "SkyFree",
    Path.home() / ".config" / "skyfree",
)
REPO_ROOT = Path(__file__).resolve().parents[2]


def config_paths() -> list[Path]:
    return [d / "config.json" for d in CONFIG_DIRS]


def load_config() -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for path in reversed(config_paths()):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update(data)
            except Exception:
                pass
    return merged


def load_deepseek_api_key() -> str:
    env = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env:
        return env
    if os.environ.get("SKYFREE_DISABLE_CONFIG", "").strip() in ("1", "true", "yes"):
        return ""
    cfg = load_config()
    for key in ("deepseek_api_key", "api_key"):
        value = cfg.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "DEEPSEEK_API_KEY":
                return value.strip().strip('"').strip("'")
    return ""


def save_deepseek_api_key(api_key: str) -> Path:
    key = api_key.strip()
    primary = config_paths()[0]
    primary.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if primary.is_file():
        try:
            existing = json.loads(primary.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                data.update(existing)
        except Exception:
            pass
    data["deepseek_api_key"] = key
    primary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(primary, 0o600)
    return primary
