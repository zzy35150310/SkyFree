"""阶段七运行时接入冒烟脚本（可复现证据，不修改任何训练数据或既有产物）。

用法：
  .venv/bin/python runtime/predictor_phase7_smoke.py \
      --out-dir training/outputs/predictor/v1_phase7_runtime_eval

说明：
  * 输入图像是脚本内确定性生成的合成测试帧（640×400 纯色+矩形），**不是真实桌面数据**；
  * 只验证：v1 运行时 Torch/ONNX 一致性、CPU 延迟、关闭/回退、统一接口与 FIM v2 并存、
    影子模式预测 vs weak_label 对比日志；
  * 这些数字仅代表运行时接入与性能，不代表任何真实世界准确率。

输出目录若非空会拒绝覆盖（避免覆盖已有产物）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.fim_ondemand import OnDemandFIM  # noqa: E402
from runtime.fim_predictor_v1 import (  # noqa: E402
    DEFAULT_V1_CHECKPOINT,
    DEFAULT_V1_ONNX,
    V1PredictorRuntime,
    format_future_v1,
)
from runtime.fim_runtime_api import FIMRuntime  # noqa: E402


def make_frame(i: int, changed: bool = False, size=(640, 400)) -> Image.Image:
    base = (90 + (i * 7) % 50, 110, 130)
    img = Image.new("RGB", size, base)
    d = ImageDraw.Draw(img)
    d.rectangle((40, 30, 260, 90), fill=(220, 220, 230))
    d.rectangle((360 + i * 4, 180, 520 + i * 4, 300), fill=(160, 170, 200))
    if changed:
        d.rectangle((300, 120, 480, 260), fill=(245, 245, 250))
    return img


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(float(s[idx]), 4)


def run_backend(backend: str, frames: list[Image.Image], repeat: int) -> dict:
    rt = V1PredictorRuntime(backend=backend)
    last = None
    for i, frame in enumerate(frames):
        last = rt.observe(frame, ts=float(i) * 0.5)
    for _ in range(10):  # warmup
        rt.observe(frames[-1], ts=100.0)
    lat = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = rt.observe(frames[-1], ts=200.0)
        wall = (time.perf_counter() - t0) * 1000.0
        lat.append(wall)
        if res is None or "error" in res:
            raise RuntimeError(f"{backend} failed: {res}")
    assert last is not None
    keys = (
        "backend", "arch", "change_type", "component", "intent",
        "time_to_change", "time_sigma", "confidence",
        "uncertainty_score", "uncertainty_flag", "future_state",
    )
    out = {
        "backend_active": rt.summary()["backend_active"],
        "model_loaded": rt.model_loaded,
        "source": rt.source,
        "last": {k: last.get(k) for k in keys},
        "observe_wall_ms_median": pct(lat, 0.5),
        "observe_wall_ms_p95": pct(lat, 0.95),
        "inference_latency_ms_last": last.get("latency_ms"),
        "repeat": repeat,
    }
    rt.close()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", default=str(
            REPO_ROOT / "training" / "outputs" / "predictor" / "v1_phase7_runtime_eval"
        )
    )
    parser.add_argument("--repeat", type=int, default=40)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refuse to overwrite non-empty out dir: {out_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    torch_res = run_backend("torch", [make_frame(i) for i in range(8)], args.repeat)
    onnx_res = run_backend("onnx", [make_frame(i) for i in range(8)], args.repeat)
    state_diff = float(np.max(np.abs(
        np.asarray(torch_res["last"]["future_state"])
        - np.asarray(onnx_res["last"]["future_state"])
    )))
    diff = {
        "future_state_max_abs_diff": round(state_diff, 8),
        "time_abs_diff": round(abs(
            torch_res["last"]["time_to_change"] - onnx_res["last"]["time_to_change"]
        ), 8),
        "confidence_abs_diff": round(abs(
            torch_res["last"]["confidence"] - onnx_res["last"]["confidence"]
        ), 8),
        "uncertainty_abs_diff": round(abs(
            torch_res["last"]["uncertainty_score"] - onnx_res["last"]["uncertainty_score"]
        ), 8),
        "same_change_type": torch_res["last"]["change_type"] == onnx_res["last"]["change_type"],
        "same_uncertainty_flag": (
            torch_res["last"]["uncertainty_flag"] == onnx_res["last"]["uncertainty_flag"]
        ),
    }

    # 影子模式：预测 vs 1 秒后真实帧 weak_label（auto_diff），写入独立新文件
    shadow_log = out_dir / "shadow_comparison.jsonl"
    shadow_rt = V1PredictorRuntime(
        backend="onnx", shadow_log_path=shadow_log, shadow_horizon_s=1.0,
    )
    shadow_rt.observe(make_frame(0), ts=1000.0)
    shadow_rt.observe(make_frame(1), ts=1000.5)
    shadow_rt.observe(make_frame(1, changed=True), ts=1001.0)
    shadow_rt.observe(make_frame(1, changed=True), ts=1002.0)
    shadow_summary = shadow_rt.summary()["shadow"]

    # 统一接口：FIM v2（当前感知）+ Predictor v1（未来预测）同时工作
    current = OnDemandFIM()
    predictor = V1PredictorRuntime(backend="onnx")
    unified_rt = FIMRuntime(current=current, predictor=predictor)
    unified_rt.analyze(make_frame(0))
    unified = unified_rt.analyze(make_frame(1, changed=True))
    fim2 = unified["current"]["result"] or {}
    fut = unified["future"]["result"] or {}

    # 关闭 Predictor：FIM v2 仍正常工作
    current2 = OnDemandFIM()
    unified_off = FIMRuntime(current=current2, predictor=V1PredictorRuntime(backend="off"))
    unified_off.analyze(make_frame(0))
    off_payload = unified_off.analyze(make_frame(1, changed=True))
    unified_rt.close()
    unified_off.close()
    shadow_rt.close()

    report = {
        "schema": "skyfree.fim.phase7.runtime_smoke.v1",
        "note": (
            "deterministic synthetic test frames only; validates runtime integration and "
            "latency, NOT real-world accuracy"
        ),
        "checkpoint": str(DEFAULT_V1_CHECKPOINT),
        "onnx": str(DEFAULT_V1_ONNX),
        "torch": torch_res,
        "onnx_runtime": onnx_res,
        "torch_vs_onnx_diff": diff,
        "shadow": {
            "summary": shadow_summary,
            "formatted_line": format_future_v1(
                {"change_type": "appear", "component": "button", "intent": "click",
                 "time_to_change": 0.8, "confidence": 0.7, "uncertainty_score": 0.2,
                 "uncertainty_flag": False, "backend": "onnx"}
            ),
            "log_first_line": json.loads(shadow_log.read_text(encoding="utf-8").splitlines()[0])
            if shadow_log.is_file() else None,
        },
        "unified": {
            "schema": unified.get("schema"),
            "mode": unified.get("mode"),
            "current_model": unified["current"]["model"],
            "future_model": unified["future"]["model"],
            "fim_v2_changed": fim2.get("changed"),
            "fim_v2_model_loaded": current.model_loaded,
            "fim_v2_error": current.load_error,
            "fim_v2_prediction": fim2.get("prediction"),
            "future_available": unified["future"]["available"],
            "future_backend": fut.get("backend"),
            "future_error": fut.get("error"),
            "future_summary": format_future_v1(fut),
            "safety": unified["safety"],
        },
        "predictor_off": {
            "future_enabled": off_payload["future"]["enabled"],
            "future_result": off_payload["future"]["result"],
            "fim_v2_changed": (off_payload["current"]["result"] or {}).get("changed"),
            "fim_v2_model_loaded": current2.model_loaded,
            "fim_v2_prediction": (off_payload["current"]["result"] or {}).get("prediction"),
        },
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "torch": {k: torch_res[k] for k in (
            "backend_active", "model_loaded", "observe_wall_ms_median",
            "observe_wall_ms_p95", "inference_latency_ms_last",
        )},
        "onnx": {k: onnx_res[k] for k in (
            "backend_active", "model_loaded", "observe_wall_ms_median",
            "observe_wall_ms_p95", "inference_latency_ms_last",
        )},
        "torch_vs_onnx_diff": diff,
        "shadow_summary": shadow_summary,
        "unified": report["unified"],
        "predictor_off": report["predictor_off"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())