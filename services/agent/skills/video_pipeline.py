"""Smart video-editing pipeline: SKILL.md + LLM multi-step plan + ffmpeg execution.

Falls back to the deterministic rule parser (video_edit.parse_video_task) when
no LLM is available or the model's plan is invalid.
"""
from __future__ import annotations

import asyncio
import json
import threading
import os
from pathlib import Path
from typing import Any

from . import video_edit as ve
from . import video_extra as vx
from .registry import find_skill

ALL_OPS = set(ve.OPS) | set(vx.EXTRA_OPS)

_PLAN_SYSTEM = """你是 SkyFree 的视频剪辑规划器。根据用户任务、视频元数据和技能说明，输出一个 JSON 对象：
{"summary": "一句话说明", "steps": [{"op": "<操作>", "params": {...}, "input": "<可选路径>", "output": "<可选路径>"}]}
规则：
- op 只能是：trim, concat, extract_audio, to_gif, compress, resize, add_subtitles, extract_frame, speed,
  crop, rotate, flip, mute, add_music, volume。
- 多步任务按顺序拆成 steps；后一步默认使用前一步的输出，不要重复写 input。
- 不要编造文件路径；输入文件用提供的 input 路径，背景音乐/字幕等辅助文件需在 params 中给出真实路径。
- 输出路径可省略（系统会自动命名，绝不覆盖输入）。
- 只输出 JSON，不要 markdown。
"""


def _run_coro(coro: Any) -> Any:
    """Run a coroutine even when called from inside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result: dict[str, Any] = {}

    def _worker() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _resolve_inputs(text: str, workspace_dirs: Any = None) -> list[str]:
    try:
        plan = ve.parse_video_task(text, workspace_dirs)
        return list(plan.get("inputs") or ([plan["input"]] if plan.get("input") else []))
    except Exception:
        pass
    dirs = ve._search_dirs(ve._normalize_dirs(workspace_dirs))  # type: ignore[attr-defined]
    try:
        paths = ve._extract_paths(text, ve._VIDEO_EXT_PATTERN, dirs)  # type: ignore[attr-defined]
        if paths:
            return paths
    except Exception:
        pass
    newest = ve._newest_files(dirs, limit=2)  # type: ignore[attr-defined]
    return newest


def _validate_plan(data: dict[str, Any], default_input: str | None) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("plan must be an object")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("plan.steps must be a non-empty list")
    out_steps: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("each step must be an object")
        op = str(step.get("op", "")).strip().lower()
        if op not in ALL_OPS:
            raise ValueError(f"unsupported op: {op}")
        params = step.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("step.params must be an object")
        entry: dict[str, Any] = {"op": op, "params": params}
        if isinstance(step.get("input"), str) and step["input"].strip():
            entry["input"] = step["input"].strip()
        elif op == "concat" and isinstance(step.get("inputs"), list):
            entry["inputs"] = [str(p) for p in step["inputs"]]
        elif default_input:
            entry["input"] = default_input
        if isinstance(step.get("output"), str) and step["output"].strip():
            entry["output"] = step["output"].strip()
        out_steps.append(entry)
    summary = str(data.get("summary") or "").strip()
    return {"summary": summary, "steps": out_steps}


def _auto_output(step: dict[str, Any], input_path: str) -> str:
    op = step["op"]
    if op == "extract_audio":
        return str(ve.default_output_path(input_path, op, ext=".m4a"))
    if op == "to_gif":
        return str(ve.default_output_path(input_path, op, ext=".gif"))
    if op == "extract_frame":
        return str(ve.default_output_path(input_path, op, ext=".png"))
    return str(ve.default_output_path(input_path, op))


def execute_plan(plan: dict[str, Any], *, base_input: str | None = None) -> dict[str, Any]:
    steps = plan.get("steps") or []
    if not steps:
        raise ve.VideoEditError("计划为空")
    current: str | None = base_input
    outputs: list[str] = []
    for index, step in enumerate(steps):
        op = step["op"]
        params = dict(step.get("params") or {})
        if op == "concat":
            inputs = step.get("inputs") or []
            if not inputs and current:
                inputs = [current]
            if len(inputs) < 2:
                raise ve.VideoEditError("concat 需要至少两个输入视频")
            primary = inputs[0]
        else:
            explicit = step.get("input")
            if index > 0 and current and (not explicit or explicit == base_input):
                inp = current
            else:
                inp = explicit or current
            inputs = [inp]
            if not inputs or not inputs[0]:
                raise ve.VideoEditError(f"步骤 {index + 1} ({op}) 缺少输入视频")
            primary = inputs[0]
        output = step.get("output") or _auto_output(step, primary)
        if any(Path(output).expanduser().resolve() == Path(p).expanduser().resolve() for p in inputs):
            output = str(ve.default_output_path(primary, f"{op}{index + 1}", ext=Path(output).suffix or None))
        if op in vx.EXTRA_OPS:
            produced = vx.run_extra_op(op, [str(p) for p in inputs], output, params)
        else:
            plan_step: dict[str, Any] = {
                "op": op,
                "inputs": [str(p) for p in inputs],
                "output": output,
                "params": params,
            }
            if len(inputs) == 1:
                plan_step["input"] = str(inputs[0])
            produced = ve.run_video_plan(plan_step)
        outputs.append(produced)
        current = produced
    return {"output": outputs[-1] if outputs else None, "outputs": outputs}


async def _llm_plan(text: str, skill_prompt: str, input_path: str, meta: dict[str, Any]) -> dict[str, Any]:
    from services.agent.llm import LLMClient, LLMConfig

    try:
        from services.agent.credentials import load_deepseek_api_key
        key = load_deepseek_api_key()
    except Exception:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("no api key")

    cfg = LLMConfig.preset("deepseek", api_key=key, model="deepseek-flash", thinking=False, max_tokens=1200)
    client = LLMClient(cfg)
    payload = {
        "task": text,
        "input": input_path,
        "metadata": meta,
        "available_ops": sorted(ALL_OPS),
    }
    messages = [
        {"role": "system", "content": _PLAN_SYSTEM + "\n\n" + skill_prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    resp = await client.complete_json(messages, validator=lambda d: _validate_plan(d, input_path))
    plan = _validate_plan(resp.data, input_path)
    return plan


def execute_video_task_smart(
    text: str,
    workspace_dirs: Any = None,
    *,
    use_llm: bool = True,
    llm_plan: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Entry point used by general_runner: SKILL + LLM plan, rule fallback."""
    if not ve.is_video_task(text):
        return None
    skill = find_skill(text)
    skill_prompt = skill.to_prompt() if skill else ""
    inputs = _resolve_inputs(text, workspace_dirs)
    input_path = inputs[0] if inputs else None
    meta: dict[str, Any] = {}
    if input_path:
        try:
            meta = ve.ffprobe_metadata(input_path)
        except Exception:
            meta = {}

    plan: dict[str, Any] | None = llm_plan
    plan_source = "llm" if llm_plan else "rule"
    if plan is None and use_llm and input_path and skill is not None:
        try:
            plan = _run_coro(_llm_plan(text, skill_prompt, input_path, meta))
            plan_source = "llm"
        except Exception:
            plan = None
    if plan is not None:
        try:
            result = execute_plan(plan, base_input=input_path)
            summary = plan.get("summary") or f"已完成 {len(plan.get('steps') or [])} 步视频处理"
            return {
                "ok": True,
                "output": result["output"],
                "outputs": result["outputs"],
                "summary": summary,
                "plan": plan,
                "source": plan_source,
                "skill": skill.name if skill else None,
            }
        except Exception as exc:  # noqa: BLE001
            # Fall through to the deterministic parser.
            fallback_error = str(exc)
        else:  # pragma: no cover
            fallback_error = ""
    else:
        fallback_error = ""

    result = ve.execute_video_task(text, workspace_dirs)
    if result is not None:
        result["skill"] = skill.name if skill else None
        result["source"] = "rule"
        if not result.get("ok") and fallback_error:
            result["error"] = f"{result.get('error')}（模型计划失败：{fallback_error}）"
    return result
