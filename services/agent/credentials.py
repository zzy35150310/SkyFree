"""Local credential loading for SkyFree / skyfree.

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
LOCAL_PROXY_CONFIG = Path.home() / "Desktop" / "一切皆可反代" / "config.json"


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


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


def _normalize_v1_base_url(base_url: str) -> str:
    text = (base_url or "").strip().rstrip("/")
    if not text:
        return "http://127.0.0.1:9411/v1"
    if not text.endswith("/v1"):
        text += "/v1"
    return text


def load_local_proxy_settings() -> dict[str, str]:
    """Load the local OpenAI-compatible endpoint from 一切皆可反代.

    Priority: environment variables, SkyFree config.json, then the
    reverse-proxy's own config.json (``~/Desktop/一切皆可反代/config.json``).
    """
    disabled = os.environ.get("SKYFREE_DISABLE_CONFIG", "").strip().lower() in ("1", "true", "yes")
    sky_cfg = {} if disabled else load_config()

    proxy_cfg: dict[str, Any] = {}
    candidates: list[Path] = []
    explicit = os.environ.get("SKYFREE_PROXY_CONFIG", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    elif not disabled:
        candidates.append(LOCAL_PROXY_CONFIG)
    for candidate in candidates:
        data = _read_json_object(candidate)
        if data:
            proxy_cfg = data
            break

    def _str(value: Any) -> str:
        return value.strip() if isinstance(value, str) else ""

    host = "127.0.0.1"
    port: Any = 9411
    if proxy_cfg:
        raw_host = _str(proxy_cfg.get("host")) or host
        host = "127.0.0.1" if raw_host in ("0.0.0.0", "::") else raw_host
        port = proxy_cfg.get("port") or port

    base_url = (
        _str(os.environ.get("SKYFREE_PROXY_BASE_URL"))
        or _str(sky_cfg.get("proxy_base_url"))
        or f"http://{host}:{port}/v1"
    )
    api_key = (
        _str(os.environ.get("SKYFREE_PROXY_API_KEY"))
        or _str(sky_cfg.get("proxy_api_key"))
        or _str(proxy_cfg.get("api_key"))
    )
    model = (
        _str(os.environ.get("SKYFREE_PROXY_MODEL"))
        or _str(sky_cfg.get("proxy_model"))
        or "doubao-work"
    )
    return {
        "base_url": _normalize_v1_base_url(base_url),
        "api_key": api_key,
        "model": model,
    }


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
