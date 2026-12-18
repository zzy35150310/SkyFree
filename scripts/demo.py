#!/usr/bin/env python3
"""One-command offline demo: mock screen + fake LLM through the full pipeline.

Run from repo root:
    uv run python scripts/demo.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.agent.cli import run_task  # noqa: E402


def main() -> int:
    log_path = ROOT / "logs" / "demo-events.jsonl"
    print("=== Thunder Agent offline demo (mock screen + fake LLM) ===")
    summary = asyncio.run(
        run_task(
            "click the primary action button",
            backend="mock",
            provider="fake",
            max_steps=4,
            event_log_path=log_path,
            fake_verify_sequence=[False, True],
            progress=lambda msg: print(msg, flush=True),
            run_id="demo-run",
        )
    )

    events = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    event_types = [e["type"] for e in events]
    history = summary.get("history") or []
    observations = [
        e["payload"]["observation"]
        for e in events
        if e["type"] == "observation" and isinstance(e.get("payload"), dict)
    ]
    actions_events = [
        e["payload"]
        for e in events
        if e["type"] == "action" and isinstance(e.get("payload"), dict)
    ]
    step2_obs = observations[1] if len(observations) > 1 else {}

    checks = {
        "run finished with status=done": summary["status"] == "done",
        "two steps executed": summary["steps"] == 2,
        "frame diff detected change on step 2": bool(step2_obs.get("changed")),
        "FIM intent present": bool((step2_obs.get("fim") or {}).get("intent")),
        "action executed via codebook": any(
            a.get("opcode")
            for ev in actions_events
            for a in (ev.get("result") or {}).get("actions", [])
        ),
        "motion trajectory planned": any(
            a.get("motion", {}).get("points", 0) > 1
            for ev in actions_events
            for a in (ev.get("result") or {}).get("actions", [])
        ),
        "multi-cursor scheduler used": any(
            (ev.get("result") or {}).get("schedule", {}).get("lanes")
            for ev in actions_events
        ),
        "thinking verifier passed": bool(summary["last_verify"] and summary["last_verify"]["pass"]),
        "JSONL log written": log_path.exists() and len(events) > 0,
        "log has run_done event": "run_done" in event_types,
        "tokens/cost tracked": summary["tokens"] > 0 and summary["cost_usd"] >= 0.0,
    }

    print("\n=== Pipeline assertions ===")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("\n=== Final summary ===")
    print(json.dumps({k: summary[k] for k in ("status", "state", "steps", "tokens", "cost_usd", "last_verify", "log_path")}, ensure_ascii=False, indent=2))
    print(f"event_types={event_types}")

    failed = [k for k, v in checks.items() if not v]
    if failed:
        print(f"\nFAILED assertions: {failed}", file=sys.stderr)
        return 1
    print("\nAll demo assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
