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
from typing import Any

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
from runtime.video_stream import ContinuousVideoStream  # noqa: E402
from runtime.fim_ondemand import (  # noqa: E402
    AXSnapshotHook,
    OnDemandFIM,
    OnDemandVideoAdapter,
    ScreenCaptureHook,
)
from runtime.fim_predictor_v1 import V1PredictorRuntime  # noqa: E402
from runtime.fim_runtime_api import format_future_prediction  # noqa: E402
from services.agent.real_loop import (  # noqa: E402
    DeepSeekPlanner,
    DeepSeekPlannerUnavailable,
    RealLoop,
    RealObserver,
)
from services.agent.subagents import report_to_line  # noqa: E402
from services.agent.verifier import VerifyResult  # noqa: E402


_APP_ALIASES = {
    "计算器": "calculator", "calculator": "calculator",
    "备忘录": "notes", "notes": "notes",
    "文本编辑": "textedit", "textedit": "textedit",
    "访达": "finder", "finder": "finder",
    "终端": "terminal", "terminal": "terminal",
    "系统设置": "systempreferences", "系统偏好设置": "systempreferences",
    "邮件": "mail", "信息": "messages", "日历": "ical",
    "safari": "safari", "safari浏览器": "safari",
    "chrome": "chrome", "google chrome": "chrome",
    "抖音": "douyin", "豆包": "doubao", "微信": "wechat",
    "设置": "systempreferences", "音乐": "music", "照片": "photos",
}

_QUOTED_RE = __import__("re").compile(r"[“\"'「『]([^”\"'」』]{1,200})[”\"'」』]")
_TYPE_RE = __import__("re").compile(r"(?:输入|键入|写上|写入)[：: ]?\s*(.+)$")
_SEARCH_RE = __import__("re").compile(r"(?:搜索|搜一下|查一下|查询|查找)\s*(.+)$")
_OPEN_RE = __import__("re").compile(r"(?:打开|启动|开启|运行)\s*([^，。,.!?！？\s并然后]+)")
_CALC_RE = __import__("re").compile(r"(\d+)\s*[*xX×]\s*(\d+)")


class TaskVerifier:
    """Evidence-based acceptance for general desktop tasks.

    Prevents the planner from claiming success without proof: requires at least
    one executed action and checks task-derived facts against the post-observe
    AX state (app/window/text), falling back to the planner's evidence string.
    """

    def __init__(self, *, timeout_s: float = 0.0) -> None:
        self.timeout_s = timeout_s

    @staticmethod
    def _texts(snapshot: dict) -> list[str]:
        out: list[str] = []
        for element in snapshot.get("elements") or []:
            if not isinstance(element, dict):
                continue
            for key in ("value", "title", "description"):
                value = element.get(key)
                if isinstance(value, str) and value.strip():
                    out.append(value)
        return out

    def _evaluate(self, task: str, snapshot: dict, plan: dict, actions_executed: int) -> VerifyResult:
        started = time.monotonic()
        if actions_executed <= 0:
            return VerifyResult(
                passed=False,
                reason="未执行任何动作，不能判定完成",
                raw={"actions_executed": actions_executed},
                elapsed_s=time.monotonic() - started,
                model="task",
            )
        app_name = str(snapshot.get("app_name") or "")
        bundle = str(snapshot.get("bundle_id") or "")
        window = str(snapshot.get("window_title") or "")
        texts = self._texts(snapshot)
        haystack = "\n".join([app_name, bundle, window, *texts])
        folded = haystack.casefold()
        # Normalize for number/text comparison: drop commas, spaces and bidi marks.
        norm = __import__("re").sub(r"[\s,\u200e\u200f]", "", folded)
        checks: list[tuple[str, bool]] = []

        # 1) app opened
        for match in _OPEN_RE.finditer(task):
            name = match.group(1).strip()
            if not name:
                continue
            alias = _APP_ALIASES.get(name.casefold(), name.casefold())
            checks.append((f"前台应用包含 {name}", alias in folded or name.casefold() in folded))

        # 2) text typed (quoted or after 输入)
        typed: list[str] = []
        typed.extend(_QUOTED_RE.findall(task))
        m = _TYPE_RE.search(task)
        if m:
            typed.append(m.group(1).strip().strip("“”\"'「」"))
        for needle in typed:
            needle = needle.strip()
            if needle and len(needle) >= 2:
                checks.append((f"界面文本包含 {needle!r}", needle.casefold() in folded))

        # 3) search keyword
        m = _SEARCH_RE.search(task)
        if m:
            keyword = m.group(1).strip().strip("“”\"'「」")
            if keyword:
                checks.append((f"搜索关键词 {keyword!r} 已出现在界面/标题", keyword.casefold() in folded))

        # 4) arithmetic
        m = _CALC_RE.search(task)
        if m:
            result = str(int(m.group(1)) * int(m.group(2)))
            checks.append((f"界面显示计算结果 {result}", result in norm))

        # 5) planner evidence
        evidence = str(plan.get("evidence") or "").strip()
        if evidence:
            tokens = __import__("re").findall(r"[\w\u4e00-\u9fff]+", evidence.casefold())
            tokens = [t for t in tokens if len(t) >= 2]
            if tokens:
                matched = any(t in norm for t in tokens)
            else:
                matched = __import__("re").sub(r"[\s,\u200e\u200f]", "", evidence.casefold()) in norm
            checks.append(("规划器证据与界面一致", matched))

        if not checks:
            if evidence:
                return VerifyResult(
                    passed=False,
                    reason="无法根据任务自动判定，且证据无法核对",
                    raw={"evidence": evidence},
                    elapsed_s=time.monotonic() - started,
                    model="task",
                )
            return VerifyResult(
                passed=False,
                reason="没有可验证的完成证据（规划器未给出 evidence）",
                raw={"window": window, "app_name": app_name},
                elapsed_s=time.monotonic() - started,
                model="task",
            )

        failed = [label for label, ok in checks if not ok]
        passed = not failed
        reason = "验收通过：" + "；".join(label for label, ok in checks if ok) if passed else "验收未通过：" + "；".join(failed)
        return VerifyResult(
            passed=passed,
            reason=reason,
            raw={"checks": [{"check": l, "ok": ok} for l, ok in checks]},
            elapsed_s=time.monotonic() - started,
            model="task",
        )

    def verify(self, task, observation, result=None, *, epoch=None, history=None) -> VerifyResult:
        if epoch is not None:
            epoch.raise_if_cancelled()
        snapshot = getattr(observation, "summary", None)
        if not isinstance(snapshot, dict):
            snapshot = getattr(observation, "ax", observation)
        if not isinstance(snapshot, dict):
            snapshot = {}
        plan = {}
        actions_executed = 0
        if isinstance(result, dict):
            plan = result.get("plan") or {}
            actions_executed = int(result.get("actions_executed") or 0)
        return self._evaluate(task, snapshot, plan, actions_executed)


def _make_printer():
    state = {"last_reason": ""}

    def _print_event(event: dict) -> None:
        _print_event_impl(event, state)

    return _print_event


def _print_event_impl(event: dict, state: dict) -> None:
    etype = event.get("type")
    payload = event.get("payload") or {}
    if etype == "observe":
        summary = payload.get("ax_summary") or {}
        video = payload.get("video") or {}
        video_note = f" video_frames={video.get('frames')} changes={video.get('changes')}" if video else ""
        print(
            f"[observe] step={payload.get('step')} app={summary.get('app_name')} "
            f"elements={len(summary.get('elements') or [])}{video_note}",
            flush=True,
        )
        if video.get("summary"):
            tag = "fim" if video.get("on_demand") else "video"
            print(f"[{tag}] {video.get('summary')}", flush=True)
            if video.get("future"):
                print(f"[predictor] {format_future_prediction(video.get('future'))}", flush=True)
        if payload.get("screenshot_error"):
            print("[notice] 截图不可用，已切换为仅界面元素(AX)模式", flush=True)
    elif etype == "plan":
        workers = payload.get("worker_reports") or []
        if payload.get("reason"):
            state["last_reason"] = str(payload.get("reason"))
        print(
            f"[plan] done={payload.get('done')} actions={json.dumps(payload.get('actions'), ensure_ascii=False)} "
            f"reason={payload.get('reason')!r} subagents={len(workers)}",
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
        if payload.get("passed"):
            summary = payload.get("reason") or state.get("last_reason") or "任务已完成"
            print(f"[result] 完成：{summary}", flush=True)
        else:
            detail = payload.get("reason") or state.get("last_reason") or payload.get("status")
            print(f"[result] 未完成：{detail}", flush=True)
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
    use_video: bool = False,
    use_fim: bool = True,
    fim: Any = None,
    fim_checkpoint: str | Path | None = None,
    use_predictor: bool = True,
    predictor: Any = None,
    predictor_checkpoint: str | Path | None = None,
    predictor_onnx: str | Path | None = None,
    predictor_backend: str = "auto",
    predictor_shadow_log: str | Path | None = None,
    video_fps: float = 2.0,
    video_window_s: float = 6.0,
    use_subagents: bool = True,
    subagents_every_step: bool = False,
    subagent_team: list[str] | None = None,
) -> int:
    # Fast path: local video editing via ffmpeg (no LLM, no screen control).
    try:
        from services.agent.skills.video_edit import is_video_task
        from services.agent.skills.video_pipeline import execute_video_task_smart
        if is_video_task(task):
            print(f"[plan] skill=video-editor task: {task}", flush=True)
            result = execute_video_task_smart(task)
            if result and result.get("ok"):
                outs = result.get("outputs") or [result.get("output")]
                print(f"[result] 完成：{result.get('summary') or '视频处理完成'} → {result.get('output')}", flush=True)
                if len(outs) > 1:
                    print(f"[notice] 共生成 {len(outs)} 个文件：{', '.join(str(o) for o in outs)}", flush=True)
                return 0
            detail = (result or {}).get("error") or "视频任务失败"
            print(f"[result] 未完成：{detail}", flush=True)
            return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[notice] 视频技能不可用：{exc}", flush=True)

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
    video_stream: ContinuousVideoStream | None = None
    fim_engine: OnDemandFIM | None = None
    fim_adapter: OnDemandVideoAdapter | None = None
    future_predictor: Any = None

    def _on_planner_event(kind: str, data: dict) -> None:
        if kind == "subagent":
            print(report_to_line(data), flush=True)
        elif kind == "subagents_started":
            print(f"[subagents] 派出 {data.get('workers', 0)} 个子智能体并行分析（step {data.get('step')}）", flush=True)
        elif kind == "fallback":
            print(f"[fallback] DeepSeek 不可用（{data.get('reason', '')[:80]}），已切换本地 Ollama 模型 {data.get('model')}", flush=True)

    try:
        planner = DeepSeekPlanner(
            model=model,
            subagents=use_subagents,
            subagent_team=subagent_team,
            subagents_every_step=subagents_every_step,
            on_event=_on_planner_event,
        )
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
                # Reuse the already connected daemon client so we never spawn a
                # second process (and never accidentally launch a SkyFree GUI).
                overlay = OverlayClient(client=client)
                overlay.clear_cursors()
            except Exception:
                overlay = None
        action_backend = MacOSActionBackend(client=client, permission_cache_s=0)
        screen_backend = MacOSScreenBackend(client=client)
        observer_screen: Any = screen_backend
        observer_ax: Any = client
        video_obj: Any = None
        if use_video:
            # 旧的常驻连续视频流（默认关闭）：后台线程一直截屏 + 一直算，长时间跑会很卡；
            # 需要时用 --video-stream 显式打开。
            video_stream = ContinuousVideoStream(
                screen_backend, fps=video_fps, window_s=video_window_s
            )
            video_stream.start()
            if video_fps > 0:
                await asyncio.sleep(min(2.0, max(0.4, 2.0 / video_fps)))
            video_obj = video_stream
        elif use_fim:
            # 按需 FIM（默认）：不常驻、无后台线程、不额外截屏。
            # 每次观察时只拿刚截好的这张图跟上一张做一次很小的差分，有变化才裁一小片 128x128
            # 跑一次模型；画面没变化就跳过推理。模型首次需要时才懒加载。
            fim_engine = OnDemandFIM(fim=fim, checkpoint=fim_checkpoint)
            screen_hook = ScreenCaptureHook(screen_backend)
            ax_hook = AXSnapshotHook(client)
            observer_screen = screen_hook
            observer_ax = ax_hook
            if use_predictor and str(predictor_backend).lower() != "off":
                if predictor is not None:
                    future_predictor = predictor
                else:
                    shadow_log = (
                        Path(predictor_shadow_log) if predictor_shadow_log
                        else log_root / "predictor_shadow" / f"{run_id}.jsonl"
                    )
                    future_predictor = V1PredictorRuntime(
                        checkpoint=predictor_checkpoint,
                        onnx_path=predictor_onnx,
                        backend=predictor_backend,
                        shadow_log_path=shadow_log,
                    )
            fim_adapter = OnDemandVideoAdapter(
                fim_engine,
                lambda: screen_hook.image,
                lambda: ax_hook.snapshot,
                predictor=future_predictor,
            )
            video_obj = fim_adapter
        observer = RealObserver(
            observer_screen,
            ax_client=observer_ax,
            screenshot_dir=shots_dir,
            include_base64=True,
            video=video_obj,
        )
        loop = RealLoop(
            observer=observer,
            planner=planner,
            executor=action_backend,
            verifier=TaskVerifier(),
            budget=Budget(max_steps=max_steps, max_tokens=200_000, max_cost_usd=2.0),
            event_log_path=log_path,
            on_event=_make_printer(),
            overlay=overlay,
            verify_each_step=False,
        )
        outcome = await loop.run(task, run_id=run_id)
        return 0 if outcome.status == "done" and outcome.passed else 1
    except Exception as exc:  # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if video_stream is not None:
            try:
                video_stream.stop()
            except Exception:
                pass
        if fim_adapter is not None:
            try:
                fim_adapter.close()
            except Exception:
                pass
        try:
            await planner.close()
        except Exception:
            pass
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
    parser.add_argument("--no-video", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--video-stream", action="store_true",
                        help="开启旧的常驻连续视频流（默认关闭；现在默认用按需 FIM 局部小片分析）")
    parser.add_argument("--no-fim", action="store_true", help="关闭按需 FIM 局部小片分析")
    parser.add_argument("--fim-checkpoint", default=None, help="FIM checkpoint 路径（默认 training/checkpoints/fim.pt）")
    parser.add_argument("--no-predictor", action="store_true",
                        help="关闭 FIM Predictor 1.0 未来 1 秒变化预测（默认开启，仅作影子参考）")
    parser.add_argument("--predictor-backend", choices=["auto", "onnx", "torch", "off"],
                        default="auto", help="Predictor 推理后端：auto 优先 ONNX 再回退 PyTorch；off 关闭")
    parser.add_argument("--predictor-checkpoint", default=None,
                        help="FIM Predictor v1 checkpoint 路径（默认 training/outputs/predictor/v1_phase5_en/fim_predictor_v1_best.pt）")
    parser.add_argument("--predictor-onnx", default=None,
                        help="FIM Predictor v1 ONNX 路径（默认 training/outputs/predictor/v1_phase5_en/fim_predictor_v1.onnx）")
    parser.add_argument("--predictor-shadow-log", default=None,
                        help="影子模式预测 vs 真实帧 weak_label 对比 JSONL（默认 logs/general/predictor_shadow/<run>.jsonl）")
    parser.add_argument("--video-fps", type=float, default=2.0)
    parser.add_argument("--video-window", type=float, default=6.0)
    parser.add_argument("--no-subagents", action="store_true", help="关闭并行子智能体团队")
    parser.add_argument("--subagents-every-step", action="store_true", help="每一步都重新派发子智能体")
    parser.add_argument("--team", default=None, help="逗号分隔的子智能体角色，如 ax_scout,vision_scout")
    args = parser.parse_args(argv)
    team = [t.strip() for t in args.team.split(",") if t.strip()] if args.team else None
    return asyncio.run(
        run_task(
            args.task,
            max_steps=args.max_steps,
            model=args.model,
            log_dir=args.log_dir,
            run_id=args.run_id,
            binary=args.binary,
            use_overlay=not args.no_overlay,
            use_video=bool(args.video_stream) and not bool(args.no_video),
            use_fim=not args.no_fim,
            fim_checkpoint=args.fim_checkpoint,
            use_predictor=not args.no_predictor and args.predictor_backend != "off",
            predictor_checkpoint=args.predictor_checkpoint,
            predictor_onnx=args.predictor_onnx,
            predictor_backend=args.predictor_backend,
            predictor_shadow_log=args.predictor_shadow_log,
            video_fps=args.video_fps,
            video_window_s=args.video_window,
            use_subagents=not args.no_subagents,
            subagents_every_step=args.subagents_every_step,
            subagent_team=team,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
