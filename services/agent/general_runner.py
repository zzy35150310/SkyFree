"""General DeepSeek-driven desktop task runner (screenshot + AX -> actions -> verify).

Used by SkyFree for arbitrary user requests. Unlike ``services.agent.cli`` (which
uses the 4096-entry action codebook), this runner gives DeepSeek the real
screenshot and Accessibility tree and executes the returned native actions.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.adapters.macos import MacOSScreenBackend, find_agentd_binary  # noqa: E402
from services.agent.adapters.macos_exec import (  # noqa: E402
    MacOSActionBackend,
    MacOSDaemonClient,
    MacOSExecError,
)
from services.agent.orchestrator import Budget  # noqa: E402
from services.agent.overlay import OverlayClient  # noqa: E402
from services.agent.real_loop import (  # noqa: E402
    DeepSeekPlanner,
    DeepSeekPlannerUnavailable,
    RealLoop,
    RealObserver,
)


def _print_event(event: dict) -> None:
    etype = event.get("type")
    payload = event.get("payload") or {}
    if etype == "observe":
        summary = payload.get("ax_summary") or {}
        print(
            f"[observe] step={payload.get('step')} app={summary.get('app_name')} "
            f"elements={len(summary.get('elements') or [])}",
            flush=True,
        )
    elif etype == "plan":
        print(
            f"[plan] done={payload.get('done')} actions={json.dumps(payload.get('actions'), ensure_ascii=False)} "
            f"reason={payload.get('reason')!r}",
            flush=True,
        )
    elif etype == "action":
        result = payload.get("result") or {}
        print(
            f"[action] {json.dumps(payload.get('action'), ensure_ascii=False)} "
            f"ok={result.get('ok')} err={result.get('error_code') or result.get('message')}",
            flush=True,
        )
    elif etype == "verify":
        print(f"[verify] pass={payload.get('pass')} reason={payload.get('reason')!r}", flush=True)
    elif etype == "run_done":
        print(
            f"[done] status={payload.get('status')} steps={payload.get('steps')} "
            f"passed={payload.get('passed')} reason={payload.get('reason')!r}",
            flush=True,
        )
    elif etype in ("run_cancelled", "budget_exceeded", "error"):
        print(f"[{etype}] {json.dumps(payload, ensure_ascii=False)}", flush=True)


async def run_task(
    task: str,
    *,
    max_steps: int = 12,
    model: str | None = None,
    log_dir: str | Path | None = None,
    run_id: str | None = None,
    binary: str | Path | None = None,
    use_overlay: bool = True,
) -> int:
    path = find_agentd_binary(str(binary) if binary else None)
    if path is None:
        print("error: thunder-agentd not found. Run `swift build --package-path native`.", file=sys.stderr)
        return 2
    client = MacOSDaemonClient(path, timeout_s=10.0, max_restarts=1)
    try:
        client.request("ping", timeout_s=5.0)
    except MacOSExecError as exc:
        print(f"error: cannot connect to thunder-agentd: {exc}", file=sys.stderr)
        return 2

    overlay: OverlayClient | None = None
    try:
        planner = DeepSeekPlanner(model=model)
    except DeepSeekPlannerUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        client.close()
        return 2

    log_root = Path(log_dir).expanduser() if log_dir else ROOT / "logs" / "general"
    log_root.mkdir(parents=True, exist_ok=True)
    run_id = run_id or f"task-{time.strftime('%Y%m%d-%H%M%S')}"
    log_path = log_root / f"{run_id}.jsonl"
    shots_dir = log_root / "screenshots"

    try:
        if use_overlay:
            try:
                overlay = OverlayClient(binary=path)
                overlay.clear_cursors()
            except Exception:
                overlay = None
        action_backend = MacOSActionBackend(client=client, permission_cache_s=0)
        screen_backend = MacOSScreenBackend(client=client)
        observer = RealObserver(
            screen_backend,
            ax_client=client,
            screenshot_dir=shots_dir,
            include_base64=True,
        )
        loop = RealLoop(
            observer=observer,
            planner=planner,
            executor=action_backend,
            verifier=None,
            budget=Budget(max_steps=max_steps, max_tokens=200_000, max_cost_usd=2.0),
            event_log_path=log_path,
            on_event=_print_event,
            overlay=overlay,
        )
        outcome = await loop.run(task, run_id=run_id)
        return 0 if outcome.status == "done" and outcome.passed else 1
    except Exception as exc:  # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            if overlay is not None:
                overlay.clear_cursors()
                overlay.close()
        except Exception:
            pass
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m services.agent.general_runner")
    parser.add_argument("--task", required=True, help="natural language task")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--model", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--binary", default=None)
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(
        run_task(
            args.task,
            max_steps=args.max_steps,
            model=args.model,
            log_dir=args.log_dir,
            run_id=args.run_id,
            binary=args.binary,
            use_overlay=not args.no_overlay,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
