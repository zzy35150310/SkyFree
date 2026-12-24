"""Phase 6 测试：真实评测系统（分组指标、误报率、混淆矩阵、提前量、性能/资源与输出文件）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from predictor.benchmark_v1 import (
    _select_real_records,
    confusion_matrix,
    lead_time_metrics,
    per_class_false_positive_rates,
    run_benchmark,
)
from predictor.model_v1 import StructuredFIMPredictor
from predictor.onnx_v1 import export_onnx
from synth import CHANGE_TYPES, COMPONENTS, INTENTS


def _make_real_processed(root: Path, n: int = 4) -> Path:
    records = []
    for i in range(n):
        sid = f"r{i}"
        sdir = root / "samples" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(i + 10)
        hist = rng.integers(0, 256, size=(8, 64, 64), dtype=np.uint8)
        np.save(sdir / "history.npy", hist)
        cur = Image.new("RGB", (128, 128), (230, 235, 245))
        ImageDraw.Draw(cur).rectangle((10 + i * 5, 10, 60, 50), fill=(30, 90, 200))
        cur.save(sdir / "frame.jpg")
        fut = cur.copy()
        ImageDraw.Draw(fut).rectangle((50, 60, 115, 110), fill=(240, 140, 30))
        fut.save(sdir / "future.jpg")
        c = i % len(CHANGE_TYPES)
        comp = i % len(COMPONENTS)
        intent = i % len(INTENTS)
        rec = {
            "id": sid, "session_id": f"real-session-{i % 2}", "split": "test",
            "source": "real_desktop",
            "label_source": "human" if i == 0 else "weak_label",
            "label_confidence": 0.95 if i == 0 else 0.45,
            "history": f"samples/{sid}/history.npy",
            "frame": f"samples/{sid}/frame.jpg",
            "future": f"samples/{sid}/future.jpg",
            "dt_seconds": 1.0,
            "labels": {
                "future_change_type": CHANGE_TYPES[c],
                "future_component": COMPONENTS[comp],
                "future_intent": INTENTS[intent],
                "time_to_change": 1.0 if c == 0 else 0.4,
            },
            "meta": {
                "app": "Finder" if i % 2 == 0 else "SkyFreeEvalHarness",
                "scenario": "window_change",
                "time_to_change": 1.0 if c == 0 else 0.4,
                "dt_seconds": 1.0,
            },
        }
        records.append(rec)
    with (root / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return root


def test_false_positive_rate_and_confusion_matrix_math():
    targets = np.array([0, 0, 1, 1])
    preds = np.array([0, 1, 1, 1])
    rates = per_class_false_positive_rates(preds, targets, ["zero", "one", "two"])
    r0, r1 = rates["zero"], rates["one"]
    assert r0["tp"] == 1 and r0["fp"] == 0 and r0["fn"] == 1 and r0["tn"] == 2
    assert r0["false_positive_rate"] == 0.0 and r0["false_discovery_rate"] == 0.0
    assert r1["tp"] == 2 and r1["fp"] == 1 and r1["fn"] == 0 and r1["tn"] == 1
    assert r1["false_positive_rate"] == pytest.approx(0.5)
    assert r1["false_discovery_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert rates["two"]["false_positive_rate"] == 0.0 and rates["two"]["false_discovery_rate"] is None
    cm = confusion_matrix(preds, targets, 3)
    assert cm == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    assert sum(sum(row) for row in cm) == 4


def test_lead_time_metrics_basic():
    # sample 0: true change at 0.4s, predicted time 0.2s (early by 0.2s), correct class
    # sample 1: no change (time 1.0), predicted none, predicted time 0.8s
    samples = [
        {"change_idx": 1, "component_idx": 0, "intent_idx": 1, "time_true": 0.4},
        {"change_idx": 0, "component_idx": 1, "intent_idx": 0, "time_true": 1.0},
    ]
    def _probs(hot: int, n: int = 9) -> np.ndarray:
        p = np.full(n, 0.01, dtype=np.float32)
        p[hot] = 0.92
        return p
    items = [
        {"change_prob": _probs(1), "component_prob": _probs(0),
         "intent_prob": _probs(1), "time_pred": 0.2},
        {"change_prob": _probs(0), "component_prob": _probs(1),
         "intent_prob": _probs(0), "time_pred": 0.8},
    ]
    lead = lead_time_metrics(samples, items)
    assert lead["n_positive_change"] == 1 and lead["n_no_change"] == 1
    assert lead["detection_rate_predicted_any_change"] == 1.0
    assert lead["detection_rate_exact_change_class"] == 1.0
    assert lead["mean_true_change_time_s"] == pytest.approx(0.4)
    assert lead["mean_lead_error_s"] == pytest.approx(-0.2, abs=1e-6)
    assert lead["mean_abs_lead_error_s"] == pytest.approx(0.2, abs=1e-6)
    assert lead["false_alarm_rate_on_no_change"] == 0.0


def test_run_benchmark_end_to_end_outputs_and_no_overwrite(tmp_path):
    data = _make_real_processed(tmp_path / "data", 4)
    model = StructuredFIMPredictor().eval()
    onnx = tmp_path / "m.onnx"
    export_onnx(model, onnx)
    out = tmp_path / "bench"
    res = run_benchmark(
        data_dirs=[data], out_dir=out, model=model, onnx_path=onnx,
        latency_iters=3, resource_seconds=0.4,
    )
    assert res["status"] == "insufficient_real_samples"
    assert res["data"]["n_samples_evaluated"] == 4
    assert res["data"]["n_sessions"] == 2
    assert res["data"]["sources"] == ["real_desktop"]
    assert res["by_label_source"]["human"]["n_samples"] == 1
    assert res["by_label_source"]["weak_label"]["n_samples"] == 3
    assert set(res["by_app"]) == {"Finder", "SkyFreeEvalHarness"}
    assert len(res["overall"]["false_positive_by_change_type"]) == len(CHANGE_TYPES)
    assert res["overall"]["false_positive_by_change_type"]["none"]["support"] == 1
    assert res["overall"]["n_samples"] == 4
    for name in ("benchmark.json", "benchmark.md", "confusion_matrix.json",
                 "error_samples.json", "error_report.md", "performance.json",
                 "performance_report.md"):
        assert (out / name).is_file(), name
    assert "insufficient_real_samples" in (out / "benchmark.md").read_text(encoding="utf-8")
    assert "human" in (out / "benchmark.md").read_text(encoding="utf-8")

    cms = json.loads((out / "confusion_matrix.json").read_text(encoding="utf-8"))
    assert len(cms["change_type"]["matrix"]) == len(CHANGE_TYPES)
    assert sum(sum(r) for r in cms["change_type"]["matrix"]) == 4
    assert len(cms["intent"]["matrix"]) == len(INTENTS)
    perf = json.loads((out / "performance.json").read_text(encoding="utf-8"))
    assert perf["latency"]["torch_cpu"]["iters"] == 3
    assert perf["latency"]["onnx_cpu"]["iters"] == 3
    assert perf["latency"]["onnx_bytes"] > 1000
    assert perf["latency"]["torch_onnx_max_abs_diff_over_all_samples"] < 1e-4
    assert perf["continuous_runtime"]["iterations"] > 0
    assert perf["continuous_runtime"]["duration_s"] > 0
    assert "persistence_baseline" in perf
    errors = json.loads((out / "error_samples.json").read_text(encoding="utf-8"))
    assert errors["n_total"] == 4
    for s in errors["samples"]:
        assert s["label_source"] in ("human", "weak_label")
        assert "true" in s and "pred" in s and "reasons" in s

    with pytest.raises(FileExistsError):
        run_benchmark(data_dirs=[data], out_dir=out, model=model, onnx_path=onnx,
                      latency_iters=1, resource_seconds=0.3)


def test_synthetic_excluded_by_default(tmp_path):
    data = _make_real_processed(tmp_path / "data", 2)
    synth_root = tmp_path / "synth"
    (synth_root / "samples" / "s1").mkdir(parents=True)
    rec = {
        "id": "s1", "session_id": "synth-1", "split": "val", "source": "synthetic",
        "label_source": "synthetic", "history": "samples/s1/history.npy",
        "frame": "samples/s1/frame.jpg", "future": "samples/s1/future.jpg",
        "labels": {"future_change_type": "none", "future_component": "unknown",
                   "future_intent": "idle", "time_to_change": 1.0},
        "meta": {"app": "synth"},
    }
    (synth_root / "labels.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    rows = []
    for root in (data, synth_root):
        for line in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line); r["_root"] = str(root); rows.append(r)
    real = _select_real_records(rows, include_synthetic=False)
    assert len(real) == 2 and all(r["source"] == "real_desktop" for r in real)
    both = _select_real_records(rows, include_synthetic=True)
    assert len(both) == 3
    only_synth = _select_real_records(
        [r for r in rows if r["source"] == "synthetic"], include_synthetic=False
    )
    assert only_synth == []
    model = StructuredFIMPredictor().eval()
    onnx = tmp_path / "m.onnx"
    export_onnx(model, onnx)
    with pytest.raises(ValueError):
        run_benchmark(data_dirs=[synth_root], out_dir=tmp_path / "o", model=model,
                      onnx_path=onnx, latency_iters=1, resource_seconds=0.3)