"""阶段五 ONNX 导出与 CPU 延迟/一致性验证（FIM Predictor 1.0 方案 B）。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from predictor.model_v1 import (
    SEQ_LEN,
    SEQ_SIZE,
    StructuredFIMPredictor,
    UI_DIM,
)

ONNX_INPUT_NAMES = ["history", "dt", "ui_state"]
ONNX_OUTPUT_NAMES = [
    "future_state", "change_type_logits", "component_logits",
    "intent_logits", "time_to_change", "time_sigma", "confidence_logit",
]


class OnnxWrapper(nn.Module):
    """把 dict 输出包装成固定 tuple，便于 ONNX 导出与跨运行时比对。"""

    def __init__(self, model: StructuredFIMPredictor) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        history: torch.Tensor,
        dt: torch.Tensor,
        ui_state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.model(history, dt=dt, ui_state=ui_state)
        return (
            out["future_state"],
            out["change_type"],
            out["component"],
            out["intent"],
            out["time"],
            out["time_sigma"],
            out["confidence_logit"],
        )


def export_onnx(
    model: StructuredFIMPredictor,
    path: str | Path,
    *,
    opset: int = 17,
    overwrite: bool = False,
) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"ONNX file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    wrapper = OnnxWrapper(model).eval()
    dummy = (
        torch.zeros(1, SEQ_LEN, SEQ_SIZE, SEQ_SIZE, dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
        torch.zeros(1, UI_DIM, dtype=torch.float32),
    )
    dynamic_axes = {name: {0: "batch"} for name in ONNX_INPUT_NAMES + ONNX_OUTPUT_NAMES}
    kwargs: dict[str, Any] = dict(
        input_names=ONNX_INPUT_NAMES,
        output_names=ONNX_OUTPUT_NAMES,
        opset_version=int(opset),
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(path), **kwargs)
    if was_training:
        model.train()
    return path


def _sample_inputs(batch: int = 1, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    history = torch.randn(batch, SEQ_LEN, SEQ_SIZE, SEQ_SIZE, generator=g)
    dt = torch.ones(batch)
    ui = torch.zeros(batch, UI_DIM)
    return history, dt, ui


def torch_latency_ms(
    model: nn.Module,
    history: torch.Tensor,
    dt: torch.Tensor,
    ui: torch.Tensor,
    *,
    iters: int = 100,
    warmup: int = 20,
    threads: int = 1,
) -> dict[str, float]:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(int(threads))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(warmup):
                model(history, dt=dt, ui_state=ui)
            times: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                model(history, dt=dt, ui_state=ui)
                times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(old_threads)
        if was_training:
            model.train()
    times.sort()
    n = len(times)
    p95 = min(n - 1, max(0, int(round(0.95 * (n - 1)))))
    return {
        "iters": n, "threads": int(threads),
        "median_ms": round(times[n // 2], 4),
        "p95_ms": round(times[p95], 4),
        "mean_ms": round(sum(times) / n, 4),
    }


def verify_and_benchmark_onnx(
    model: StructuredFIMPredictor,
    onnx_path: str | Path,
    *,
    iters: int = 100,
    warmup: int = 20,
    threads: int = 1,
) -> dict[str, Any]:
    """用 onnxruntime 校验 PyTorch/ONNX 输出一致性并测 CPU 单线程延迟。"""
    import onnxruntime as ort

    history, dt, ui = _sample_inputs(1)
    model.eval()
    wrapper = OnnxWrapper(model).eval()
    with torch.no_grad():
        torch_outs = wrapper(history, dt, ui)
    np_inputs = {
        "history": history.numpy().astype(np.float32),
        "dt": dt.numpy().astype(np.float32),
        "ui_state": ui.numpy().astype(np.float32),
    }
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    onnx_outs = sess.run(ONNX_OUTPUT_NAMES, np_inputs)
    diffs: dict[str, float] = {}
    for name, t in zip(ONNX_OUTPUT_NAMES, torch_outs):
        diffs[name] = round(float(np.max(np.abs(t.numpy() - onnx_outs[ONNX_OUTPUT_NAMES.index(name)]))), 8)
    for _ in range(warmup):
        sess.run(ONNX_OUTPUT_NAMES, np_inputs)
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(ONNX_OUTPUT_NAMES, np_inputs)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    n = len(times)
    p95 = min(n - 1, max(0, int(round(0.95 * (n - 1)))))
    return {
        "onnx_path": str(onnx_path),
        "onnx_bytes": Path(onnx_path).stat().st_size,
        "providers": sess.get_providers(),
        "max_abs_diff": diffs,
        "max_abs_diff_overall": round(max(diffs.values()), 8),
        "onnx_cpu_latency": {
            "iters": n, "threads": int(threads),
            "median_ms": round(times[n // 2], 4),
            "p95_ms": round(times[p95], 4),
            "mean_ms": round(sum(times) / n, 4),
        },
    }


__all__ = [
    "ONNX_INPUT_NAMES", "ONNX_OUTPUT_NAMES", "OnnxWrapper",
    "export_onnx", "torch_latency_ms", "verify_and_benchmark_onnx",
]