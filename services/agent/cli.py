"""End-to-end CLI demo for thunder-agent.

Pipeline: capture -> frame diff -> FIM intent -> worker-pool planner (non-thinking)
-> action codebook -> motion trajectory -> multi-cursor schedule -> execution
-> thinking verifier -> JSONL event log.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from packages.protocol.codebook import Opcode, decode, encode
from runtime.crop import crop_regions
from runtime.cursor import ActionRequest, CursorManager, VirtualCursor
from runtime.diff import diff_frames
from runtime.motion import plan_motion
from services.agent.adapters.base import ActionBackend, ScreenBackend
from services.agent.adapters.mock import MockActionBackend, MockScreen
from services.agent.adapters.native import (
    NativeActionBackend,
    NativeClient,
    NativeScreenBackend,
)
from services.agent.llm import LLMClient, LLMConfig
from services.agent.orchestrator import Budget, Orchestrator
from services.agent.verifier import Verifier
from services.agent.workers.pool import WorkerPool
from training.infer import FIMError, FIMStub, load_fim

PLANNER_SYSTEM_PROMPT = (
    "You are a desktop agent planner. Choose 1-3 actions from the 4096-entry "
    "action codebook. Reply with ONLY JSON: "
    '{"actions":[{"code":<0..4095>,"region_id":<string|null>,'
    '"cursor_id":<string|null>,"metadata":{}}],"done":false}. '
    "Code layout: code=(opcode<<8)|(target<<4)|param; opcodes: "
    "move=1,click=2,double_click=3,right_click=4,scroll=5,type=6,key=7,drag=8,"
    "wait=9,confirm=10,cancel=11,focus=12,select=13,paste=14,done=15; "
    "targets 4..15 map to region slots 0..11, 1=screen center."
)


def parse_budget_arg(text: str | None) -> dict[str, float]:
    if not text:
        return {}
    raw = text.strip()
    out: dict[str, float] = {}
    if raw.startswith("{"):
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("--budget JSON must be an object")
        items = list(data.items())
    else:
        items = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"invalid --budget item: {part!r} (expected key=value)")
            k, v = part.split("=", 1)
            items.append((k.strip(), v.strip()))
    aliases = {
        "steps": "max_steps",
        "max_steps": "max_steps",
        "tokens": "max_tokens",
        "max_tokens": "max_tokens",
        "cost": "max_cost_usd",
        "cost_usd": "max_cost_usd",
        "max_cost": "max_cost_usd",
        "max_cost_usd": "max_cost_usd",
    }
    for k, v in items:
        key = aliases.get(str(k).strip().lower())
        if key is None:
            raise ValueError(f"unknown budget key: {k!r}")
        val = float(v)
        out[key] = int(val) if key in ("max_steps", "max_tokens") else val
    return out


def validate_plan(data: dict[str, Any]) -> dict[str, Any]:
    actions_raw = data.get("actions", [])
    if actions_raw is None:
        actions_raw = []
    if not isinstance(actions_raw, list):
        raise ValueError("actions must be a list")
    actions: list[dict[str, Any]] = []
    for item in actions_raw:
        if isinstance(item, int):
            item = {"code": item}
        if not isinstance(item, dict) or "code" not in item:
            raise ValueError("each action must be an object with 'code'")
        code = int(item["code"])
        if not 0 <= code <= 4095:
            raise ValueError(f"action code out of range: {code}")
        meta = item.get("metadata") or {}
        if not isinstance(meta, dict):
            raise ValueError("action metadata must be an object")
        actions.append(
            {
                "code": code,
                "region_id": item.get("region_id"),
                "cursor_id": item.get("cursor_id"),
                "wait_ms": int(item.get("wait_ms", 0) or 0),
                "metadata": meta,
            }
        )
    return {"actions": actions, "done": bool(data.get("done", False))}


def _extract_payload(messages: list[dict[str, Any]]) -> dict[str, Any]:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            try:
                data = json.loads(msg.get("content", "{}"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
    return {}


def make_fake_worker_handler(plan_sequence: list[dict[str, Any]] | None = None):
    seq = list(plan_sequence or [])
    calls = 0

    def handler(messages: list[dict], thinking: bool | None):
        nonlocal calls
        calls += 1
        if seq:
            return seq.pop(0) if len(seq) > 1 else seq[0]
        payload = _extract_payload(messages)
        obs = payload.get("observation") or {}
        regions = obs.get("regions") or []
        target = 4 if regions else 1
        region_id = regions[0].get("id") if regions else None
        code = encode(Opcode.CLICK, target, 0)
        return {
            "actions": [{"code": code, "region_id": region_id, "metadata": {}}],
            "done": False,
        }

    return handler


def make_fake_verifier_handler(pass_sequence: list[bool] | None = None):
    seq = list(pass_sequence or [])
    calls = 0

    def handler(messages: list[dict], thinking: bool | None):
        nonlocal calls
        calls += 1
        if seq:
            ok = seq.pop(0) if len(seq) > 1 else seq[0]
            return {"pass": bool(ok), "reason": "scripted verify", "next_action": None}
        payload = _extract_payload(messages)
        result = payload.get("action_result") or {}
        ok = bool(result.get("ok")) and bool(result.get("actions"))
        return {
            "pass": ok,
            "reason": "action executed" if ok else "action failed",
            "next_action": None if ok else "retry",
        }

    return handler


def _build_llms(
    provider: str,
    *,
    fake_plan_sequence: list[dict[str, Any]] | None = None,
    fake_verify_sequence: list[bool] | None = None,
    worker_llm: LLMClient | None = None,
    verifier_llm: LLMClient | None = None,
) -> tuple[LLMClient, LLMClient]:
    if provider not in ("fake", "deepseek"):
        raise ValueError(f"unsupported provider: {provider!r}")
    if provider == "fake":
        w = worker_llm or LLMClient(
            LLMConfig(
                provider="fake",
                fake=True,
                model="deepseek-flash",
                thinking=False,
                fake_handler=make_fake_worker_handler(fake_plan_sequence),
            )
        )
        v = verifier_llm or LLMClient(
            LLMConfig(
                provider="fake",
                fake=True,
                model="deepseek-v4-pro",
                thinking=True,
                fake_handler=make_fake_verifier_handler(fake_verify_sequence),
            )
        )
        return w, v
    from .credentials import load_deepseek_api_key

    api_key = load_deepseek_api_key()
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Export it or use --provider fake."
        )
    if worker_llm is None:
        cfg = LLMConfig.preset("deepseek", api_key=api_key, thinking=False)
        cfg.input_cost_per_mtok = 0.27
        cfg.output_cost_per_mtok = 1.10
        worker_llm = LLMClient(cfg)
    if verifier_llm is None:
        cfg = LLMConfig.preset("deepseek", api_key=api_key, thinking=True)
        cfg.input_cost_per_mtok = 0.27
        cfg.output_cost_per_mtok = 1.10
        verifier_llm = LLMClient(cfg)
    return worker_llm, verifier_llm


def _backend_action(
    decoded: Any,
    *,
    center: tuple[float, float],
    metadata: dict[str, Any],
    region_id: str | None,
) -> dict[str, Any]:
    op = decoded.opcode
    x, y = center
    if op is Opcode.MOVE:
        return {"type": "move", "x": x, "y": y}
    if op is Opcode.CLICK:
        return {"type": "click", "x": x, "y": y, "button": "left", "clicks": 1}
    if op is Opcode.DOUBLE_CLICK:
        return {"type": "double_click", "x": x, "y": y}
    if op is Opcode.RIGHT_CLICK:
        return {"type": "right_click", "x": x, "y": y}
    if op is Opcode.DRAG:
        return {
            "type": "drag",
            "from_x": x,
            "from_y": y,
            "to_x": float(metadata.get("to_x", x + 80)),
            "to_y": float(metadata.get("to_y", y)),
            "duration_ms": int(metadata.get("duration_ms", 300)),
        }
    if op is Opcode.SCROLL:
        return {
            "type": "scroll",
            "dx": float(metadata.get("dx", 0)),
            "dy": float(metadata.get("dy", -120 if decoded.param == 0 else decoded.param * 40)),
            "x": x,
            "y": y,
        }
    if op is Opcode.TYPE:
        return {"type": "type", "text": str(metadata.get("text", ""))}
    if op is Opcode.PASTE:
        return {"type": "type", "text": str(metadata.get("text", ""))}
    if op is Opcode.KEY:
        out: dict[str, Any] = {"type": "key"}
        if "keycode" in metadata:
            out["keycode"] = int(metadata["keycode"])
        else:
            out["keycode"] = int(decoded.param)
        if metadata.get("modifiers"):
            out["modifiers"] = metadata["modifiers"]
        return out
    if op is Opcode.WAIT:
        return {"type": "wait", "ms": int(metadata.get("ms", max(1, decoded.param) * 100))}
    if op in (Opcode.FOCUS, Opcode.SELECT):
        return {"type": "ax_press", "element_id": str(region_id or metadata.get("element_id", ""))}
    if op in (Opcode.CONFIRM, Opcode.CANCEL, Opcode.NOOP, Opcode.DONE):
        return {"type": "wait", "ms": 1}
    return {"type": "wait", "ms": 1}


def _summarize_motion(plan: Any) -> dict[str, Any]:
    pts = plan.points
    if not pts:
        return {"hz": plan.hz, "duration_s": round(plan.duration_s, 4), "points": 0}
    mid = pts[len(pts) // 2]
    return {
        "hz": plan.hz,
        "duration_s": round(plan.duration_s, 4),
        "distance": round(plan.distance, 2),
        "points": len(pts),
        "samples": [pts[0].to_dict(), mid.to_dict(), pts[-1].to_dict()],
    }


async def run_task(
    task: str,
    *,
    backend: str = "mock",
    provider: str = "fake",
    budget: Budget | None = None,
    max_steps: int | None = None,
    once: bool = False,
    event_log_path: str | Path | None = None,
    fim: Any = None,
    fim_path: str | Path | None = None,
    screen: ScreenBackend | None = None,
    action_backend: ActionBackend | None = None,
    native_bin: str | Path | None = None,
    worker_llm: LLMClient | None = None,
    verifier_llm: LLMClient | None = None,
    fake_plan_sequence: list[dict[str, Any]] | None = None,
    fake_verify_sequence: list[bool] | None = None,
    cancel_event: asyncio.Event | None = None,
    progress: Callable[[str], Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run one task end-to-end and return outcome + log path."""
    emit = progress or (lambda msg: print(msg, flush=True))
    budget = budget or Budget()
    if max_steps is not None:
        budget.max_steps = int(max_steps)
    if once:
        budget.max_steps = min(budget.max_steps, 1)
    if event_log_path is None:
        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        event_log_path = log_dir / f"events-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl"
    log_path = Path(event_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if fim is not None:
        fim_model = fim
    elif fim_path is not None:
        fim_model = load_fim(fim_path)
    else:
        fim_model = FIMStub()

    native_client: NativeClient | None = None
    if backend == "mock":
        screen = screen or MockScreen()
        action_backend = action_backend or MockActionBackend(screen)  # type: ignore[arg-type]
    elif backend == "native":
        native_client = NativeClient(binary=native_bin)
        screen = screen or NativeScreenBackend(native_client)
        action_backend = action_backend or NativeActionBackend(native_client)
    else:
        raise ValueError(f"unsupported backend: {backend!r}")

    w_llm, v_llm = _build_llms(
        provider,
        fake_plan_sequence=fake_plan_sequence,
        fake_verify_sequence=fake_verify_sequence,
        worker_llm=worker_llm,
        verifier_llm=verifier_llm,
    )
    pool = WorkerPool(max_concurrency=2, default_deadline_s=15.0, llm=w_llm)
    verifier = Verifier(v_llm, thinking=True)
    cursor_mgr = CursorManager()
    cursor_mgr.add_cursor(VirtualCursor("c1", position=(0.0, 0.0), backend="cg"))
    cursor_mgr.add_cursor(VirtualCursor("c2", position=(0.0, 0.0), backend="cg"))

    state: dict[str, Any] = {
        "prev": None,
        "frame_id": 0,
        "last_obs": None,
        "action_seq": 0,
    }

    async def observer(task_text: str, token: Any) -> dict[str, Any]:
        frame = screen.capture()  # type: ignore[union-attr]
        state["frame_id"] += 1
        if state["prev"] is None:
            diff = diff_frames(frame, frame)
        else:
            diff = diff_frames(state["prev"], frame)
        state["prev"] = frame
        regions = [
            {
                "id": f"r{i}",
                "x": r.x,
                "y": r.y,
                "w": r.w,
                "h": r.h,
                "tile_count": r.tile_count,
                "mean_mse": round(r.mean_mse, 6),
            }
            for i, r in enumerate(diff.regions)
        ]
        if diff.regions:
            patches = crop_regions(frame, diff.regions[:1])
            crop_img = patches[0].image if patches else frame
        else:
            crop_img = frame
        fim_out = fim_model.predict(crop_img)
        obs = {
            "frame_id": state["frame_id"],
            "width": frame.size[0],
            "height": frame.size[1],
            "changed": diff.changed,
            "dhash_hamming": diff.dhash_hamming,
            "regions": regions,
            "fim": fim_out,
        }
        state["last_obs"] = obs
        emit(
            f"[observe] frame={obs['frame_id']} {obs['width']}x{obs['height']} "
            f"changed={obs['changed']} regions={len(regions)} "
            f"fim={fim_out['change_type']}/{fim_out['component']}/{fim_out['intent']} "
            f"conf={fim_out['confidence']:.2f}"
        )
        return obs

    async def planner(
        task_text: str, observation: Any, history: list[dict[str, Any]], token: Any
    ) -> dict[str, Any]:
        payload = {
            "task": task_text,
            "observation": observation,
            "history": history,
        }
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        res = await pool.submit_llm(
            messages,
            validator=validate_plan,
            thinking=False,
            dedupe=False,
        )
        if not res.ok:
            raise RuntimeError(f"planner worker failed: {res.error}")
        plan = dict(res.value)
        meta = res.meta or {}
        usage = meta.get("usage") or {}
        plan["usage"] = {
            "tokens": int(usage.get("total_tokens", 0) or 0),
            "cost_usd": float(meta.get("cost_usd", 0.0) or 0.0),
        }
        desc = []
        for a in plan.get("actions", []):
            d = decode(int(a["code"]))
            desc.append(f"{d.opcode.name.lower()}(t{d.target},p{d.param})")
        emit(f"[plan] done={plan.get('done')} actions={desc or ['<none>']}")
        return plan

    async def executor(actions: list[dict[str, Any]], token: Any) -> dict[str, Any]:
        obs = state["last_obs"] or {}
        width = int(obs.get("width", 640))
        height = int(obs.get("height", 360))
        regions = list(obs.get("regions") or [])
        requests: list[ActionRequest] = []
        meta_by_id: dict[str, dict[str, Any]] = {}
        for idx, act in enumerate(actions):
            state["action_seq"] += 1
            aid = f"a{state['action_seq']}"
            decoded = decode(int(act["code"]))
            region_id = act.get("region_id")
            region = None
            if region_id:
                region = next((r for r in regions if r.get("id") == region_id), None)
            if region is None and decoded.target >= 4:
                slot = decoded.target - 4
                if 0 <= slot < len(regions):
                    region = regions[slot]
            if region is None and decoded.target in (3, 4) and regions:
                region = regions[0]
            if region is not None:
                bbox = (int(region["x"]), int(region["y"]), int(region["w"]), int(region["h"]))
            else:
                bbox = (width // 2 - 20, height // 2 - 20, 40, 40)
            center = (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0)
            cursor_id = act.get("cursor_id") or ("c1" if idx % 2 == 0 else "c2")
            if cursor_id not in cursor_mgr.cursor_ids:
                cursor_id = "c1"
            cursor = cursor_mgr.cursor(cursor_id)
            motion = plan_motion(
                cursor.position,
                center,
                target_width=max(float(bbox[2]), 40.0),
                hz=90,
                rng=random.Random(state["action_seq"]),
                bounds=(0.0, 0.0, float(width), float(height)),
            )
            is_ax = decoded.opcode in (
                Opcode.TYPE, Opcode.KEY, Opcode.FOCUS, Opcode.SELECT, Opcode.PASTE
            )
            req = ActionRequest(
                action_id=aid,
                cursor_id=cursor_id,
                region_id=region.get("id") if region else None,
                bbox=bbox,
                window_id=region.get("window_id") if region else None,
                backend="ax" if is_ax else "cg",
                duration_s=motion.duration_s,
                code=int(act["code"]),
                priority=0,
            )
            requests.append(req)
            meta_by_id[aid] = {
                "decoded": decoded,
                "center": center,
                "metadata": act.get("metadata") or {},
                "region_id": region.get("id") if region else None,
                "motion": motion,
                "cursor_id": cursor_id,
            }

        schedule = cursor_mgr.plan(requests, start_time=0.0)
        if schedule.paused:
            emit("[execute] paused by user takeover")
            return {"ok": False, "paused": True, "actions": [], "usage": {}}

        executed: list[dict[str, Any]] = []
        ok = True
        for entry in schedule.entries:
            aid = entry.action.action_id
            info = meta_by_id[aid]
            decoded = info["decoded"]
            cursor = cursor_mgr.cursor(entry.cursor_id)
            cursor.position = info["center"]
            action_dict = _backend_action(
                decoded,
                center=info["center"],
                metadata=info["metadata"],
                region_id=info["region_id"],
            )
            epoch = getattr(token, "epoch", None)
            result = action_backend.execute(action_dict, epoch=epoch)  # type: ignore[union-attr]
            ok = ok and bool(result.get("ok", True))
            executed.append(
                {
                    "action_id": aid,
                    "code": int(decoded.code),
                    "opcode": decoded.opcode.name.lower(),
                    "target": decoded.target,
                    "param": decoded.param,
                    "cursor_id": entry.cursor_id,
                    "region_id": info["region_id"],
                    "bbox": list(entry.action.bbox or ()),
                    "start_s": round(entry.start_s, 4),
                    "end_s": round(entry.end_s, 4),
                    "motion": _summarize_motion(info["motion"]),
                    "backend_action": action_dict,
                    "result": result,
                }
            )
            emit(
                f"[execute] {aid} {decoded.opcode.name.lower()} code={decoded.code} "
                f"cursor={entry.cursor_id} region={info['region_id']} "
                f"start={entry.start_s:.3f}s dur={entry.end_s - entry.start_s:.3f}s "
                f"points={len(info['motion'].points)} ok={result.get('ok')}"
            )
        return {
            "ok": ok,
            "actions": executed,
            "schedule": {
                "total_duration_s": round(schedule.total_duration_s, 4),
                "lanes": [
                    {"lane_id": lane.lane_id, "kind": lane.kind, "entries": len(lane.entries)}
                    for lane in schedule.lanes
                ],
                "conflicts": len(schedule.conflicts),
            },
            "usage": {},
        }

    async def _verified(task_text, observation, result, token=None, history=None):
        res = await verifier.verify(
            task_text, observation, result, epoch=token, history=history
        )
        emit(
            f"[verify] pass={res.passed} reason={res.reason!r} "
            f"tokens={res.usage.get('total_tokens', 0)} cost=${res.cost_usd:.6f}"
        )
        return res

    orch = Orchestrator(
        observer=observer,
        planner=planner,
        executor=executor,
        verifier=_verified,
        budget=budget,
        event_log_path=log_path,
    )
    watcher: asyncio.Task[Any] | None = None
    if cancel_event is not None:
        async def _watch() -> None:
            await cancel_event.wait()
            orch.cancel()

        watcher = asyncio.create_task(_watch())

    emit(
        f"[run] task={task!r} backend={backend} provider={provider} "
        f"budget={orch.ledger.snapshot()} log={log_path}"
    )
    try:
        outcome = await orch.run(task, run_id=run_id)
    finally:
        if watcher is not None:
            watcher.cancel()
        await pool.close()
        try:
            screen.close()  # type: ignore[union-attr]
        except Exception:
            pass
        try:
            action_backend.close()  # type: ignore[union-attr]
        except Exception:
            pass
        if native_client is not None:
            native_client.close()

    summary = {
        "status": outcome.status,
        "state": outcome.state.value,
        "run_id": outcome.run_id,
        "steps": outcome.steps,
        "budget": outcome.budget,
        "tokens": outcome.budget.get("tokens", 0),
        "cost_usd": outcome.budget.get("cost_usd", 0.0),
        "last_verify": outcome.last_verify.to_dict() if outcome.last_verify else None,
        "error": outcome.error,
        "history": outcome.history,
        "log_path": str(log_path),
        "event_count": len(orch.events.events),
    }
    emit(
        f"[done] status={summary['status']} steps={summary['steps']} "
        f"tokens={summary['tokens']} cost=${summary['cost_usd']:.6f} "
        f"verify={summary['last_verify']} log={summary['log_path']}"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m services.agent.cli",
        description="Thunder Agent end-to-end CLI demo",
    )
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one desktop task end-to-end")
    run.add_argument("--task", required=True, help="natural language task")
    run.add_argument("--backend", choices=["mock", "native"], default="mock")
    run.add_argument("--provider", choices=["fake", "deepseek"], default="fake")
    run.add_argument("--max-steps", type=int, default=None)
    run.add_argument(
        "--budget",
        default=None,
        help="budget as JSON or comma key=value, e.g. 'steps=5,tokens=5000,cost=0.5'",
    )
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--max-cost", type=float, default=None)
    run.add_argument("--once", action="store_true", help="debug a single step")
    run.add_argument("--log", default=None, help="JSONL event log path")
    run.add_argument("--fim", default=None, help="FIM checkpoint/ONNX path (default: FIMStub)")
    run.add_argument("--native-bin", default=None, help="path to thunder-agentd")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "run":
        return 2
    try:
        budget_kwargs = parse_budget_arg(args.budget)
        budget = Budget(
            max_steps=int(budget_kwargs.get("max_steps", 20)),
            max_tokens=int(budget_kwargs.get("max_tokens", 100_000)),
            max_cost_usd=float(budget_kwargs.get("max_cost_usd", 1.0)),
        )
        if args.max_steps is not None:
            budget.max_steps = args.max_steps
        if args.max_tokens is not None:
            budget.max_tokens = args.max_tokens
        if args.max_cost is not None:
            budget.max_cost_usd = args.max_cost
        summary = asyncio.run(
            run_task(
                args.task,
                backend=args.backend,
                provider=args.provider,
                budget=budget,
                once=args.once,
                event_log_path=args.log,
                fim_path=args.fim,
                native_bin=args.native_bin,
            )
        )
    except KeyboardInterrupt:
        print("\n[cancelled] interrupted by user", file=sys.stderr)
        return 3
    except (FIMError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    status = summary["status"]
    return 0 if status == "done" else 2 if status == "paused_budget" else 3 if status == "cancelled" else 1


if __name__ == "__main__":
    raise SystemExit(main())
