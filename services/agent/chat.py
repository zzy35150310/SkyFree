"""SkyFree chat assistant: general Q&A without touching the desktop.

Provider order:
- ``local_proxy`` (一切皆可反代, default Doubao Work on 127.0.0.1:9411)
- ``deepseek`` (via credentials loader)
- ``ollama`` (local fallback)
- canned reply when all providers are unavailable.

Set ``SKYFREE_CHAT_PROVIDER`` (or SkyFree config.json ``chat_provider``) to
``auto`` / ``deepseek`` / ``local_proxy`` / ``ollama`` to pin one provider.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.llm import LLMClient, LLMConfig, LLMError  # noqa: E402

SYSTEM_PROMPT = (
    "你是 SkyFree（本地 macOS 桌面智能体）里的 AI 助手。用简洁、友好的中文回答。"
    "你既可以像普通助手一样回答问题、写作、解释概念，也可以提醒用户："
    "如果要真正操作电脑（打开应用、点击、输入、剪视频等），可以直接用“打开…”“帮我剪视频…”这样的指令，"
    "我会切到桌面执行模式。回答尽量短，控制在 3-6 句。"
)

HISTORY_DIR = Path.home() / "Library" / "Application Support" / "SkyFree"
HISTORY_FILE = HISTORY_DIR / "chat_history.json"
MAX_HISTORY = 20


def _load_history(session: str) -> list[dict[str, str]]:
    path = HISTORY_DIR / f"chat_history_{session}.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [m for m in data if isinstance(m, dict)][-MAX_HISTORY:]
    except Exception:
        pass
    return []


def _save_history(session: str, history: list[dict[str, str]]) -> None:
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        path = HISTORY_DIR / f"chat_history_{session}.json"
        path.write_text(json.dumps(history[-MAX_HISTORY:], ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def clear_history(session: str = "default") -> None:
    path = HISTORY_DIR / f"chat_history_{session}.json"
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _canned(message: str) -> str:
    lower = message.lower()
    if any(k in lower for k in ("你是谁", "介绍一下", "你能做什么", "你会什么")):
        return (
            "我是 SkyFree，一个本地 macOS 桌面智能体：可以像助手一样回答问题，"
            "也可以直接操作电脑——打开应用、点击输入、剪辑视频等。"
            "想让我动手时，直接说“打开计算器并计算 56×78”或“把桌面最新的视频剪成前 5 秒”。"
        )
    if any(k in lower for k in ("谢谢", "thanks")):
        return "不客气，有需要随时叫我。"
    return "你好，我是 SkyFree。可以问我问题，也可以直接让我操作电脑（比如“打开计算器”“帮我剪视频”）。"


_PROVIDER_ALIASES = {
    "proxy": "local_proxy",
    "reverse_proxy": "local_proxy",
    "everything_proxy": "local_proxy",
    "ecbp": "local_proxy",
    "反代": "local_proxy",
    "一切皆可反代": "local_proxy",
}
_VALID_PROVIDERS = ("auto", "deepseek", "local_proxy", "ollama")


def selected_provider(provider: str | None = None) -> str:
    raw = (provider or "").strip().lower()
    if not raw:
        raw = os.environ.get("SKYFREE_CHAT_PROVIDER", "").strip().lower()
    if not raw:
        try:
            from services.agent.credentials import load_config
            value = load_config().get("chat_provider")
            raw = value.strip().lower() if isinstance(value, str) else ""
        except Exception:
            raw = ""
    raw = _PROVIDER_ALIASES.get(raw, raw) or "auto"
    return raw if raw in _VALID_PROVIDERS else "auto"


def _provider_order(provider: str) -> list[str]:
    if provider == "auto":
        return ["deepseek", "local_proxy", "ollama"]
    return [provider]


async def _ask_provider(provider: str, messages: list[dict[str, str]]) -> str:
    if provider == "deepseek":
        try:
            from services.agent.credentials import load_deepseek_api_key
            key = load_deepseek_api_key()
        except Exception:
            key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise LLMError("DEEPSEEK_API_KEY 未设置")
        cfg = LLMConfig.preset("deepseek", api_key=key, model="deepseek-flash", thinking=False, max_tokens=800)

    elif provider == "local_proxy":
        from services.agent.credentials import load_local_proxy_settings
        settings = load_local_proxy_settings()
        if not settings.get("api_key"):
            raise LLMError("反代 API Key 未配置（检查 一切皆可反代/config.json 或 SKYFREE_PROXY_API_KEY）")
        timeout = float(os.environ.get("SKYFREE_PROXY_TIMEOUT", "180") or "180")
        cfg = LLMConfig.preset(
            "local_proxy",
            base_url=settings["base_url"],
            api_key=settings["api_key"],
            model=settings.get("model") or "doubao-work",
            thinking=None,
            max_tokens=800,
            timeout_s=timeout,
            max_retries=0,
        )

    elif provider == "ollama":
        cfg = LLMConfig.preset(
            "ollama",
            api_key="ollama",
            model=os.environ.get("SKYFREE_OLLAMA_MODEL", "qwen3:0.6b"),
            thinking=False,
            max_tokens=600,
            timeout_s=30.0,
        )

    else:
        raise LLMError(f"未知 provider: {provider}")

    resp = await LLMClient(cfg).complete(messages)
    text = (resp.content or "").strip()
    if not text:
        raise LLMError("模型返回空内容")
    return text


async def chat(
    message: str,
    *,
    session: str = "default",
    use_history: bool = True,
    provider: str | None = None,
) -> dict[str, Any]:
    history = _load_history(session) if use_history else []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": message}]

    chosen = selected_provider(provider)
    order = _provider_order(chosen)
    errors: list[str] = []
    reply: str | None = None
    model_used = "canned"

    for name in order:
        try:
            reply = await _ask_provider(name, messages)
            model_used = name
            break
        except Exception as exc:  # noqa: BLE001
            # In auto mode a missing DeepSeek key / missing proxy key is expected;
            # only record real attempt failures or errors for an explicit provider.
            if chosen == "auto" and isinstance(exc, LLMError) and (
                "未设置" in str(exc) or "未配置" in str(exc)
            ):
                continue
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    if not reply:
        reply = _canned(message)
        model_used = "canned"

    if use_history:
        history.extend([{"role": "user", "content": message}, {"role": "assistant", "content": reply}])
        _save_history(session, history)

    return {"ok": True, "reply": reply, "model": model_used, "provider": chosen, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m services.agent.chat")
    parser.add_argument("--message", required=True)
    parser.add_argument("--session", default="default")
    parser.add_argument("--provider", default=None, choices=["auto", "deepseek", "local_proxy", "ollama"])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args(argv)
    if args.clear:
        clear_history(args.session)
        print("history cleared")
        return 0
    result = asyncio.run(chat(args.message, session=args.session, use_history=not args.no_history, provider=args.provider))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["reply"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
