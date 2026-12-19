#!/usr/bin/env python3
"""Live DeepSeek smoke test: one real chat request (text + optional image).

Requires ``DEEPSEEK_API_KEY`` in the environment. Without a key it prints
usage instructions and exits non-zero, so it is safe to run in CI.

Examples:
  export DEEPSEEK_API_KEY="sk-..."
  uv run python scripts/deepseek_smoke.py
  uv run python scripts/deepseek_smoke.py --model deepseek-flash --thinking off
  uv run python scripts/deepseek_smoke.py --model deepseek-v4-pro --thinking on
  uv run python scripts/deepseek_smoke.py --image screenshot.png --prompt "描述图片"
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.llm import (  # noqa: E402
    LLMClient,
    LLMConfig,
    LLMError,
    user_message_with_images,
)

USAGE = """\
DeepSeek smoke test

Usage:
  export DEEPSEEK_API_KEY="sk-..."
  uv run python scripts/deepseek_smoke.py [options]

Options:
  --prompt TEXT           Prompt to send (default: 用一句话介绍你自己。)
  --model MODEL           deepseek-flash (default) or deepseek-v4-pro
  --thinking {auto,on,off}  Thinking mode (auto: off for flash, on for v4-pro)
  --image PATH            Optional image (PNG/JPEG/GIF/WebP) to attach
  --json                  Request JSON object output
  --stream                Use SSE streaming
  --max-tokens N          Max completion tokens (default: 512)
  --timeout S             Request timeout seconds (default: 60)
  --base-url URL          Override API base URL (default: DEEPSEEK_BASE_URL or
                          https://api.deepseek.com)

Optional cost env vars (per million tokens, CNY/USD as you prefer):
  DEEPSEEK_INPUT_COST_PER_MTOK
  DEEPSEEK_CACHE_HIT_COST_PER_MTOK
  DEEPSEEK_OUTPUT_COST_PER_MTOK
"""


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="deepseek_smoke.py",
        description="Send one real request to DeepSeek and print response/usage/elapsed time.",
    )
    parser.add_argument("--prompt", default="用一句话介绍你自己。")
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--thinking", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--image", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--base-url", default=None)
    return parser.parse_args(argv)


def _resolve_thinking(mode: str, model: str) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    return "pro" in model.lower()


def _env_float(name: str) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


async def _run(args: argparse.Namespace, api_key: str) -> int:
    thinking = _resolve_thinking(args.thinking, args.model)
    preset = LLMConfig.preset(
        "deepseek",
        api_key=api_key,
        model=args.model,
        thinking=thinking,
    )
    cfg = LLMConfig(
        provider="deepseek",
        base_url=args.base_url or os.environ.get("DEEPSEEK_BASE_URL") or preset.base_url,
        api_key=api_key,
        model=args.model,
        thinking=thinking,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        max_retries=2,
        retry_backoff_s=0.5,
        stream=args.stream,
        input_cost_per_mtok=_env_float("DEEPSEEK_INPUT_COST_PER_MTOK"),
        cache_hit_input_cost_per_mtok=_env_float("DEEPSEEK_CACHE_HIT_COST_PER_MTOK"),
        output_cost_per_mtok=_env_float("DEEPSEEK_OUTPUT_COST_PER_MTOK"),
    )

    if args.image:
        image_path = Path(args.image).expanduser()
        if not image_path.is_file():
            print(f"error: image file not found: {image_path}", file=sys.stderr)
            return 1
        if "pro" in args.model.lower():
            print(
                "error: deepseek-v4-pro does not support image input; "
                "use deepseek-flash",
                file=sys.stderr,
            )
            return 1
        messages = [user_message_with_images(args.prompt, [image_path])]
    else:
        messages = [{"role": "user", "content": args.prompt}]

    llm = LLMClient(cfg)
    print(f"POST {llm._endpoint()}")
    print(f"model={args.model} thinking={'on' if thinking else 'off'} "
          f"stream={args.stream} json={args.json} image={args.image or '-'}")
    start = time.monotonic()
    try:
        resp = await llm.complete(
            messages,
            thinking=thinking,
            json_mode=args.json,
            stream=args.stream,
        )
    except LLMError as exc:
        elapsed = time.monotonic() - start
        print(f"error after {elapsed:.3f}s: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - start

    print("\n--- response ---")
    print(resp.content)
    if resp.reasoning_content:
        print("\n--- reasoning_content ---")
        print(resp.reasoning_content)
    if resp.tool_calls:
        print("\n--- tool_calls ---")
        for call in resp.tool_calls:
            print(call)
    print("\n--- usage ---")
    print(resp.usage.to_dict())
    if resp.cost_usd:
        print(f"cost={resp.cost_usd:.8f}")
    print(f"elapsed_s={elapsed:.3f} attempts={resp.attempts} model={resp.model}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        from services.agent.credentials import load_deepseek_api_key
        api_key = load_deepseek_api_key()
    except Exception:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("error: DEEPSEEK_API_KEY is not set.", file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    try:
        return asyncio.run(_run(args, api_key))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
