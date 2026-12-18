import json

import torch

from bench import bench_callable, build_int8_model, make_inputs, run_benchmark
from model import FIMModel, save_checkpoint


def test_cpu_single_frame_latency():
    model = FIMModel().eval()
    frame, temporal, ax = make_inputs(1)
    with torch.no_grad():
        stats = bench_callable(lambda: model.predict(frame, temporal, ax), warmup=5, iters=30)
    assert stats["median_ms"] < 50.0, stats
    assert stats["p95_ms"] < 100.0, stats


def test_dynamic_int8_forward_runs():
    model = FIMModel().eval()
    int8 = build_int8_model(model)
    frame, temporal, ax = make_inputs(1)
    with torch.no_grad():
        out = int8(frame, temporal, ax)
    assert out["intent"].shape == (1, 8)
    assert out["change_type"].shape == (1, 9)


def test_benchmark_report_written(tmp_path):
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, FIMModel(), {"epoch": 0})
    out = tmp_path / "bench.json"
    run_benchmark(ckpt, out, iters=5, warmup=2)
    assert out.exists()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert "torch_fp32_cpu" in saved["paths"]
    assert "torchscript_cpu" in saved["paths"]
    assert "median_ms" in saved["paths"]["torch_fp32_cpu"]
    assert saved["params"] < 5_000_000
