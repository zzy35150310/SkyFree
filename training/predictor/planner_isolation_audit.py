"""P1-3 审计：真实 250K 影子预测不进入规划器/子智能体上下文。

使用真实 FIM v2 checkpoint、真实 250K ONNX Predictor 与真实 ``DeepSeekPlanner``
构造链路，但输入画面是**合成探针**（灰底 -> 白色矩形），只验证隔离行为，
不代表真实世界预测准确率。不修改模型、数据、标签或已有产物。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageDraw

from runtime.fim_ondemand import OnDemandFIM, OnDemandVideoAdapter
from runtime.fim_predictor_v1 import DEFAULT_V1_ONNX, V1PredictorRuntime
from runtime.fim_runtime_api import format_future_prediction
from services.agent.epoch import EpochManager
from services.agent.llm import LLMClient, LLMConfig
from services.agent.real_loop import DeepSeekPlanner, Observation

DEFAULT_FIM_V2 = REPO_ROOT / "training" / "checkpoints" / "fim.pt"
SYNTHETIC_NOTE = (
    "synthetic probe frames (gray -> white rectangle); only verifies planner "
    "isolation and safety flags, NOT real-world prediction accuracy"
)


def _probe_frames() -> tuple[Image.Image, Image.Image]:
    base = Image.new("RGB", (320, 240), (118, 120, 124))
    changed = base.copy()
    draw = ImageDraw.Draw(changed)
    draw.rectangle((96, 60, 224, 180), fill=(245, 245, 250))
    return base, changed


def _fake_llm(captured: list[str]) -> LLMClient:
    def handler(messages: list[dict[str, Any]], thinking: bool) -> dict[str, Any]:
        content = messages[1].get("content")
        if isinstance(content, str):
            captured.append(content)
        else:
            captured.append("".join(
                str(part.get("text") or "") for part in content or [] if isinstance(part, dict)
            ))
        return {"done": False, "reason": "audit", "actions": []}

    return LLMClient(LLMConfig(
        fake=True, api_key="audit", base_url="fake://audit", fake_handler=handler,
    ))


def run_audit(out_path: Path, fim_v2_checkpoint: Path, predictor_onnx: Path) -> dict[str, Any]:
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing audit output: {out_path}")
    base, changed = _probe_frames()
    state: dict[str, Image.Image | None] = {"image": None}

    fim_v2 = OnDemandFIM(checkpoint=fim_v2_checkpoint)
    predictor = V1PredictorRuntime(
        onnx_path=predictor_onnx, backend="onnx", calibration_enabled=True,
    )
    adapter = OnDemandVideoAdapter(fim_v2, lambda: state["image"], lambda: None, predictor=predictor)
    try:
        state["image"] = base
        first = adapter.digest()
        state["image"] = changed
        second = adapter.digest()
    finally:
        adapter.close()

    future = second.get("future") or {}
    formatted_future = format_future_prediction(future) if future else ""
    summary = str(second.get("summary") or "")
    adapter_clean = bool(summary) and "预测1s后" not in summary and (
        not formatted_future or formatted_future not in summary
    )

    # 模拟旧适配器/历史记录已经把预测文本拼进 summary 的最坏情况，验证规划器防线。
    legacy_summary = f"{summary}；{formatted_future}" if formatted_future else summary
    video = dict(second)
    video["summary"] = legacy_summary
    obs = Observation(
        screenshot_path=None,
        width=320,
        height=240,
        ax={"app_name": "AuditProbe", "elements": []},
        summary={"app_name": "AuditProbe", "elements": []},
        elapsed_ms=0.0,
        video=video,
    )
    history = [{
        "step": 1,
        "observation": {"video": {"summary": f"按需 FIM：画面无明显变化；{formatted_future}"}},
        "actions": [],
        "verify": {"pass": False, "reason": "无变化"},
    }]

    captured: list[str] = []
    planner = DeepSeekPlanner(client=_fake_llm(captured), subagents=False)
    try:
        subagent_ctx = planner._subagent_context(obs)
        token = EpochManager().start_run("p1-3-audit")
        plan = asyncio.run(planner._ask_lead("检查界面", obs, history, None))
    finally:
        asyncio.run(planner.close())

    prompt = captured[0] if captured else ""
    try:
        payload = json.loads(prompt)
    except Exception:
        payload = {}
    lead_video = payload.get("video_timeline")
    lead_history_summary = (
        ((payload.get("history") or [{}])[0].get("observation") or {}).get("video") or {}
    ).get("summary")
    subagent_summary = subagent_ctx.get("video_summary")

    checks = {
        "adapter_summary_has_no_future_marker": "预测1s后" not in summary,
        "adapter_summary_clean": adapter_clean,
        "legacy_injected_summary_has_marker": "预测1s后" in legacy_summary,
        "lead_prompt_has_no_future_marker": "预测1s后" not in prompt,
        "lead_prompt_has_no_future_line": not formatted_future or formatted_future not in prompt,
        "lead_video_timeline_clean": isinstance(lead_video, str) and "预测1s后" not in lead_video,
        "lead_history_summary_clean": isinstance(lead_history_summary, str) and "预测1s后" not in lead_history_summary,
        "subagent_video_summary_clean": isinstance(subagent_summary, str) and "预测1s后" not in subagent_summary,
        "adapter_future_preserved": bool(future) and not future.get("error"),
        "planner_returned_plan": isinstance(plan, dict) and "actions" in plan,
    }
    report = {
        "schema": "skyfree.fim.planner_isolation_audit.v1",
        "data_note": SYNTHETIC_NOTE,
        "model": predictor_onnx.name,
        "fim_v2_checkpoint": str(fim_v2_checkpoint),
        "adapter": {
            "summary": summary,
            "summary_chars": len(summary),
            "future_available": bool((second.get("unified") or {}).get("future", {}).get("available")),
            "future_formatted_for_log_only": formatted_future,
            "future_change_type": future.get("change_type"),
            "future_confidence": future.get("confidence"),
            "safety": (second.get("unified") or {}).get("safety"),
        },
        "legacy_injected_summary": legacy_summary,
        "planner": {
            "lead_video_timeline": lead_video,
            "lead_history_summary": lead_history_summary,
            "subagent_video_summary": subagent_summary,
            "lead_prompt_chars": len(prompt),
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="FIM Predictor P1-3 planner isolation audit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fim-v2-checkpoint", type=Path, default=DEFAULT_FIM_V2)
    parser.add_argument("--predictor-onnx", type=Path, default=DEFAULT_V1_ONNX)
    args = parser.parse_args()
    report = run_audit(args.out, args.fim_v2_checkpoint, args.predictor_onnx)
    print(json.dumps({
        "out": str(args.out),
        "all_checks_passed": report["all_checks_passed"],
        "checks": report["checks"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())