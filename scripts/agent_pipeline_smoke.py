"""观察 + 规划冒烟（不执行任何鼠标键盘动作）。

验证整条「小模型 → 大模型 → 子智能体」链路：
  1. 连续视频流 ContinuousVideoStream 抓屏并生成时间线 + 抽帧条
  2. RealObserver 产出 Observation（截图 + AX + video digest）
  3. DeepSeekPlanner 派出并行子智能体团队、汇总报告并给出计划
  4. DeepSeek 余额不足/不可用时自动切换到本地 Ollama

用法：
    .venv/bin/python scripts/agent_pipeline_smoke.py ["自然语言任务"]
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.video_stream import ContinuousVideoStream  # noqa: E402
from services.agent.adapters.macos import MacOSScreenBackend, find_agentd_binary  # noqa: E402
from services.agent.adapters.macos_exec import MacOSDaemonClient  # noqa: E402
from services.agent.epoch import EpochManager  # noqa: E402
from services.agent.real_loop import DeepSeekPlanner, RealObserver  # noqa: E402


def _ev(kind: str, data: dict) -> None:
    if kind == "subagent":
        ok = data.get("ok")
        body = data.get("findings") if ok else data.get("error")
        print(f"[subagent] {data.get('role')} ok={ok} {str(body)[:140]}", flush=True)
    elif kind == "fallback":
        print(f"[fallback] → {data.get('provider')} {data.get('model')} ({str(data.get('reason'))[:80]})", flush=True)
    else:
        print(f"[{kind}] {json.dumps(data, ensure_ascii=False)[:200]}", flush=True)


async def main() -> int:
    task = sys.argv[1] if len(sys.argv) > 1 else "打开计算器并计算 12*34"
    path = find_agentd_binary()
    if path is None:
        print("error: thunder-agentd not found", file=sys.stderr)
        return 2
    client = MacOSDaemonClient(path, timeout_s=10.0, max_restarts=1)
    try:
        client.request("ping", timeout_s=5.0)
        screen = MacOSScreenBackend(client=client)
        stream = ContinuousVideoStream(screen, fps=2.0, window_s=6.0)
        stream.start()
        await asyncio.sleep(2.2)
        started = time.monotonic()
        obs = RealObserver(
            screen, ax_client=client, screenshot_dir="/tmp/thunder-smoke",
            include_base64=True, video=stream,
        ).observe(run_id="smoke", step=1, phase="pre")
        stream.stop()
        print(f"[video] {obs.video.get('summary')}", flush=True)
        print(f"[images] strip={obs.video_strip_path} shot={obs.screenshot_path}", flush=True)
        planner = DeepSeekPlanner(subagents=True, on_event=_ev)
        try:
            token = EpochManager().start_run("smoke")
            plan = await planner.plan(task, obs, [], token)
            brief = {k: v for k, v in plan.items() if k not in ("worker_reports", "usage")}
            print(f"[plan] {json.dumps(brief, ensure_ascii=False)[:600]}", flush=True)
            reports = plan.get("worker_reports") or []
            ok_n = sum(1 for r in reports if r.get("ok", True))
            print(f"[done] provider={planner._provider} subagents={ok_n}/{len(reports)} elapsed={time.monotonic()-started:.1f}s", flush=True)
            return 0 if reports else 1
        finally:
            await planner.close()
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))