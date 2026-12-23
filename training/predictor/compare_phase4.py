"""阶段四 A/B 架构对比脚本：参数量与 CPU 单线程延迟实测。

用法：
  cd training && .venv/bin/python predictor/compare_phase4.py \
      --out ../training/outputs/predictor/phase4_model_compare.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

_TRAINING_DIR = Path(__file__).resolve().parents[1]
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.model_v1 import (  # noqa: E402
    ARCH_STRUCTURED,
    ARCH_VISUAL,
    STATE_FEATURE_NAMES,
    StructuredFIMPredictor,
    VisualFeatureFIMPredictor,
    count_parameters,
)


def _layer_breakdown(model: torch.nn.Module) -> dict[str, int]:
    rows: dict[str, int] = {}
    for name, module in model.named_children():
        rows[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return rows


def _latency_ms(model: torch.nn.Module, history: torch.Tensor, dt: torch.Tensor,
                ui: torch.Tensor, iters: int, warmup: int) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(history, dt=dt, ui_state=ui)
        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(history, dt=dt, ui_state=ui)
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    n = len(times)
    p95_idx = min(n - 1, max(0, int(round(0.95 * (n - 1)))))
    return {
        "iters": n,
        "median_ms": round(times[n // 2], 4),
        "p95_ms": round(times[p95_idx], 4),
        "mean_ms": round(sum(times) / n, 4),
    }


def compare(iters: int = 60, warmup: int = 10) -> dict[str, Any]:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    history = torch.randn(1, 8, 64, 64)
    dt = torch.tensor([1.0])
    ui = torch.zeros(1, 48)

    variants: dict[str, Any] = {}
    for label, model in (
        ("A_visual_feature", VisualFeatureFIMPredictor()),
        ("B_structured_state", StructuredFIMPredictor()),
    ):
        params = count_parameters(model)
        with torch.no_grad():
            out = model(history, dt=dt, ui_state=ui)
            pred = model.predict(history, dt=dt, ui_state=ui)
        state = out["future_state"]
        variants[label] = {
            "arch": model.arch,
            "parameters": params,
            "layer_parameters": _layer_breakdown(model),
            "output_shapes": {
                "future_state": list(state.shape),
                "change_type": list(out["change_type"].shape),
                "component": list(out["component"].shape),
                "intent": list(out["intent"].shape),
                "time": list(out["time"].shape),
                "time_sigma": list(out["time_sigma"].shape),
            },
            "predict_keys": sorted(pred.keys()),
            "state_range": [round(float(state.min()), 4), round(float(state.max()), 4)],
            "cpu_latency": _latency_ms(model, history, dt, ui, iters=iters, warmup=warmup),
        }

    params_b = variants["B_structured_state"]["parameters"]
    params_a = variants["A_visual_feature"]["parameters"]
    return {
        "note": "architecture comparison only; random init weights; latency on CPU 1 thread; "
                "no accuracy or training result claimed",
        "input": {"history": [1, 8, 64, 64], "dt": [1], "ui_state": [1, 48]},
        "variants": variants,
        "delta_parameters_A_minus_B": params_a - params_b,
        "structured_state_features": list(STATE_FEATURE_NAMES),
        "selected": "B_structured_state",
        "selected_arch": ARCH_STRUCTURED,
        "other_arch": ARCH_VISUAL,
        "selection_reason": "B predicts an 8-d deterministic image-statistics state instead of "
                            "256-d pixels: ~20.7K fewer parameters, smaller output head, and "
                            "better tolerance to weak/noisy real labels; A kept as ablation.",
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare FIM Predictor 1.0 Phase 4 A/B architectures")
    p.add_argument("--out", default=str(_TRAINING_DIR / "outputs" / "predictor" / "phase4_model_compare.json"))
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--warmup", type=int, default=10)
    args = p.parse_args(argv)
    report = compare(iters=args.iters, warmup=args.warmup)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "out": str(out),
        "A_parameters": report["variants"]["A_visual_feature"]["parameters"],
        "B_parameters": report["variants"]["B_structured_state"]["parameters"],
        "delta_A_minus_B": report["delta_parameters_A_minus_B"],
        "A_cpu_median_ms": report["variants"]["A_visual_feature"]["cpu_latency"]["median_ms"],
        "B_cpu_median_ms": report["variants"]["B_structured_state"]["cpu_latency"]["median_ms"],
        "A_cpu_p95_ms": report["variants"]["A_visual_feature"]["cpu_latency"]["p95_ms"],
        "B_cpu_p95_ms": report["variants"]["B_structured_state"]["cpu_latency"]["p95_ms"],
        "selected": report["selected"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())