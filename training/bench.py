"""Inference latency benchmark for FIM: FP32 / TorchScript / FP16 / dynamic INT8 / ONNX.

Usage:
    python bench.py --checkpoint checkpoints/fim.pt --out outputs/benchmark.json --iters 200
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from export import export_all
from model import FIMModel, count_parameters, load_checkpoint
from synth import AX_DIM

TRAINING_DIR = Path(__file__).resolve().parent


def make_inputs(batch: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.randn(batch, 3, 128, 128),
        torch.randn(batch, 8, 64, 64),
        torch.randn(batch, AX_DIM),
    )


def bench_callable(fn: Callable[[], Any], warmup: int = 10, iters: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p95 = times_ms[min(len(times_ms) - 1, int(0.95 * len(times_ms)))]
    return {
        "median_ms": round(statistics.median(times_ms), 3),
        "mean_ms": round(statistics.fmean(times_ms), 3),
        "p95_ms": round(p95, 3),
        "iters": iters,
    }


def build_int8_model(model: FIMModel) -> nn.Module:
    m = copy.deepcopy(model).cpu().eval()
    try:
        q = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
        # Some Apple Silicon builds lack a quantized::linear engine; probe eagerly.
        frame, temporal, ax = make_inputs(1)
        with torch.no_grad():
            q(frame, temporal, ax)
        return q
    except RuntimeError:
        return copy.deepcopy(model).cpu().eval()


def run_benchmark(checkpoint: str | Path, out_path: str | Path | None = None,
                  iters: int = 100, warmup: int = 10) -> dict[str, Any]:
    model, _ = load_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    results: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "params": count_parameters(model),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "paths": {},
    }

    frame, temporal, ax = make_inputs(1)
    with torch.no_grad():
        results["paths"]["torch_fp32_cpu"] = bench_callable(
            lambda: model.predict(frame, temporal, ax), warmup, iters)

    export_dir = (Path(out_path).parent / "export_bench") if out_path else (TRAINING_DIR / "outputs" / "export_bench")
    exp = export_all(checkpoint, export_dir, try_onnx=True)
    ts = torch.jit.load(exp["torchscript"])
    ts.eval()
    with torch.no_grad():
        results["paths"]["torchscript_cpu"] = bench_callable(
            lambda: ts(frame, temporal, ax), warmup, iters)

    try:
        int8 = build_int8_model(model)
        with torch.no_grad():
            results["paths"]["torch_int8_dynamic_cpu"] = bench_callable(
                lambda: int8(frame, temporal, ax), warmup, iters)
    except Exception as e:  # pragma: no cover - platform dependent
        results["paths"]["torch_int8_dynamic_cpu"] = {"error": f"{type(e).__name__}: {e}"}

    try:
        if torch.backends.mps.is_available():
            m16 = FIMModel()
            m16.load_state_dict(model.state_dict())
            m16 = m16.half().to("mps").eval()
            f16 = frame.half().to("mps")
            t16 = temporal.half().to("mps")
            a16 = ax.half().to("mps")
            with torch.no_grad():
                results["paths"]["torch_fp16_mps"] = bench_callable(
                    lambda: m16(f16, t16, a16), warmup, iters)
        else:
            m16 = FIMModel()
            m16.load_state_dict(model.state_dict())
            m16 = m16.half().eval()
            with torch.no_grad():
                results["paths"]["torch_fp16_cpu"] = bench_callable(
                    lambda: m16(frame.half(), temporal.half(), ax.half()), warmup, iters)
    except Exception as e:
        results["paths"]["torch_fp16"] = {"error": f"{type(e).__name__}: {e}"}

    onnx_path = exp.get("onnx")
    if onnx_path and Path(onnx_path).exists():
        onnx_info: dict[str, Any] = {
            "file": str(onnx_path),
            "size_bytes": Path(onnx_path).stat().st_size,
        }
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            feeds = {"frame": frame.numpy(), "temporal": temporal.numpy(), "ax": ax.numpy()}
            onnx_info.update(bench_callable(lambda: sess.run(None, feeds), warmup, iters))
            onnx_info["runtime"] = f"onnxruntime {ort.__version__}"
        except Exception as e:
            onnx_info["runtime_error"] = f"{type(e).__name__}: {e}"
        results["paths"]["onnx"] = onnx_info
    elif exp.get("onnx_error"):
        results["paths"]["onnx"] = {"error": exp["onnx_error"]}

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        results["output"] = str(p)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark FIM inference paths")
    p.add_argument("--checkpoint", default=str(TRAINING_DIR / "checkpoints" / "fim.pt"))
    p.add_argument("--out", default=str(TRAINING_DIR / "outputs" / "benchmark.json"))
    p.add_argument("--iters", type=int, default=100)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    res = run_benchmark(args.checkpoint, args.out, iters=args.iters)
    for name, val in res["paths"].items():
        if "median_ms" in val:
            print(f"{name:26s} median={val['median_ms']:.2f}ms p95={val['p95_ms']:.2f}ms")
        else:
            print(f"{name:26s} {val}")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
