#!/usr/bin/env python3
"""Real end-to-end task demo: observe -> plan -> act -> verify on macOS.

Default task: open Calculator, compute 12*34 and verify the AX value is 408.
Uses the real ``thunder-agentd`` daemon (ScreenCaptureKit + AX + CGEvent).
Logs and screenshots are written to ``logs/real-task/``.

Run from repo root:
    uv run python scripts/real_task_demo.py
    uv run python scripts/real_task_demo.py --task textedit
    uv run python scripts/real_task_demo.py --planner deepseek   # needs DEEPSEEK_API_KEY
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.adapters.macos import (  # noqa: E402
    MacOSScreenBackend,
    find_agentd_binary,
)
from services.agent.adapters.macos_exec import (  # noqa: E402
    PERMISSION_HINTS,
    MacOSActionBackend,
    MacOSDaemonClient,
    MacOSExecError,
)
from services.agent.orchestrator import Budget  # noqa: E402
from services.agent.overlay import OverlayClient  # noqa: E402
from services.agent.real_loop import (  # noqa: E402
    AXVerifier,
    DeepSeekPlanner,
    DeepSeekPlannerUnavailable,
    RealLoop,
    RealObserver,
    ScriptedPlanner,
    calc_script,
    textedit_script,
)

DEFAULT_CALC_TASK = "打开计算器，计算 12*34 并验证结果为 408"
DEFAULT_TEXT = "Thunder Agent 真实闭环验证"
REQUIRED_PERMISSIONS = ("screen_recording", "accessibility", "post_events")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="real_task_demo.py",
        description="Run a real macOS observe->plan->act->verify task with thunder-agentd.",
    )
    parser.add_argument("--task", choices=["calc", "textedit"], default="calc")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="text for --task textedit")
    parser.add_argument("--planner", choices=["scripted", "deepseek"], default="scripted")
    parser.add_argument("--model", default=None, help="DeepSeek model for --planner deepseek")
    parser.add_argument("--binary", default=None, help="path to thunder-agentd")
    parser.add_argument("--log-dir", default=str(ROOT / "logs" / "real-task"))
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def _print_event(event: dict) -> None:
    etype = event.get("type")
    payload = event.get("payload") or {}
    prefix = f"[{event.get('run_id')} e{event.get('epoch')}]"
    if etype == "observe":
        summary = payload.get("ax_summary") or {}
        print(
            f"{prefix} observe({payload.get('phase')}) step={payload.get('step')} "
            f"shot={payload.get('screenshot_path')} "
            f"app={summary.get('app_name')} window={summary.get('window_title')} "
            f"elements={len(summary.get('elements') or [])} "
            f"({payload.get('elapsed_ms')}ms)",
            flush=True,
        )
    elif etype == "plan":
        print(
            f"{prefix} plan actions={json.dumps(payload.get('actions'), ensure_ascii=False)} "
            f"done={payload.get('done')} reason={payload.get('reason')!r} "
            f"({payload.get('elapsed_ms')}ms)",
            flush=True,
        )
    elif etype == "action":
        result = payload.get("result") or {}
        print(
            f"{prefix} action {json.dumps(payload.get('action'), ensure_ascii=False)} "
            f"-> ok={result.get('ok')} code={result.get('error_code')} "
            f"({payload.get('elapsed_ms')}ms)",
            flush=True,
        )
    elif etype == "verify":
        print(
            f"{prefix} verify PASS={payload.get('pass')} reason={payload.get('reason')!r} "
            f"({payload.get('elapsed_ms')}ms)",
            flush=True,
        )
    elif etype == "run_done":
        print(
            f"{prefix} run_done status={payload.get('status')} steps={payload.get('steps')} "
            f"actions={payload.get('actions_executed')} passed={payload.get('passed')} "
            f"({payload.get('elapsed_ms')}ms)",
            flush=True,
        )
    elif etype in ("run_cancelled", "budget_exceeded", "error"):
        print(f"{prefix} {etype} {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _preflight(binary: str | None) -> tuple[MacOSDaemonClient, Path]:
    path = find_agentd_binary(binary)
    if path is None:
        raise SystemExit(
            "错误：未找到 thunder-agentd。请先执行 `swift build --package-path native`，"
            "或通过 --binary / THUNDER_AGENTD_BIN 指定 daemon 路径。"
        )
    try:
        client = MacOSDaemonClient(path, timeout_s=10.0, max_restarts=1)
        client.request("ping", timeout_s=5.0)
    except MacOSExecError as exc:
        raise SystemExit(f"错误：无法连接 thunder-agentd ({path})：{exc}") from exc
    try:
        perms = client.request("permissions", {"request": False})
    except MacOSExecError as exc:
        client.close()
        raise SystemExit(f"错误：读取权限状态失败：{exc}") from exc
    missing = [key for key in REQUIRED_PERMISSIONS if perms.get(key) != "granted"]
    if missing:
        lines = ["错误：缺少 macOS 权限：" + ", ".join(missing)]
        for key in missing:
            info = PERMISSION_HINTS.get(key, {})
            lines.append(
                f"  - {info.get('name', key)}：{info.get('hint', '')} "
                f"(可执行: open \"{info.get('url', '')}\")"
            )
        client.close()
        raise SystemExit("\n".join(lines))
    return client, path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    client, binary_path = _preflight(args.binary)

    if args.task == "calc":
        task = DEFAULT_CALC_TASK
        verifier = AXVerifier(app_bundle="com.apple.calculator", value_equals="408")
        script = calc_script()
    else:
        task = f"打开 TextEdit，新建文档并输入“{args.text}”，验证文本已出现"
        verifier = AXVerifier(app_bundle="com.apple.TextEdit", text_contains=args.text)
        script = textedit_script(args.text)

    overlay = None
    try:
        if args.planner == "deepseek":
            try:
                planner = DeepSeekPlanner(model=args.model)
            except DeepSeekPlannerUnavailable as exc:
                raise SystemExit(f"错误：{exc}") from exc
        else:
            planner = ScriptedPlanner(script)

        log_dir = Path(args.log_dir).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        run_id = args.run_id or f"{args.task}-{time.strftime('%Y%m%d-%H%M%S')}"
        log_path = log_dir / f"{run_id}.jsonl"
        shots_dir = log_dir / "screenshots"

        action_backend = MacOSActionBackend(client=client, permission_cache_s=0)
        screen_backend = MacOSScreenBackend(client=client)
        observer = RealObserver(
            screen_backend,
            ax_client=client,
            screenshot_dir=shots_dir,
            include_base64=(args.planner == "deepseek"),
        )
        try:
            overlay = OverlayClient(binary=binary_path)
            overlay.clear_cursors()
        except Exception as exc:
            print(f"[overlay] 不可用，跳过虚拟光标: {exc}")
        loop = RealLoop(
            observer=observer,
            planner=planner,
            executor=action_backend,
            verifier=verifier,
            budget=Budget(max_steps=args.max_steps),
            event_log_path=log_path,
            on_event=_print_event,
            overlay=overlay,
        )
        print(f"=== Thunder Agent 真实闭环任务 ===")
        print(f"task: {task}")
        print(f"daemon: {binary_path}")
        print(f"planner: {type(planner).__name__}")
        print(f"log: {log_path}")
        outcome = asyncio.run(loop.run(task, run_id=run_id))
    finally:
        try:
            if overlay is not None:
                overlay.clear_cursors()
                overlay.close()
        except Exception:
            pass
        client.close()

    print("\n=== 结果 ===")
    print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
    print(f"events: {log_path}")
    print(f"screenshots: {shots_dir}")
    if outcome.status == "done" and outcome.passed:
        print("\nRESULT: PASS")
        return 0
    print(f"\nRESULT: FAIL ({outcome.status}: {outcome.error or (outcome.verify.reason if outcome.verify else '')})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
