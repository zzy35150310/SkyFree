"""P1-1 测试：影子对比记录 / pending / JSONL 必须有界，且聚合指标覆盖全部对比。"""
from __future__ import annotations

import gc
import tracemalloc

from PIL import Image, ImageDraw

from runtime.fim_predictor_v1 import (
    DEFAULT_SHADOW_LOG_MAX_BYTES,
    DEFAULT_SHADOW_MAX_PENDING,
    DEFAULT_SHADOW_MAX_RECORDS,
    ShadowComparisonTracker,
)

METRIC_KEYS = (
    "n_predicted", "n_compared", "weak_label_event_match_rate",
    "change_detection_accuracy", "false_positive_rate", "false_negative_rate",
    "uncertainty_flag_rate", "mean_state_mse", "mean_time_abs_error",
    "mean_confidence", "mean_uncertainty_score",
)


def _img(i: int) -> Image.Image:
    im = Image.new("RGB", (64, 64), (40, 60, 80))
    draw = ImageDraw.Draw(im)
    if i % 3 == 0:
        draw.rectangle((5 + (i % 20), 8, 30 + (i % 20), 30), fill=(220, 200, 40))
    else:
        draw.rectangle((10, 10, 20 + 2 * (i % 10), 22 + 2 * (i % 7)), fill=(180, 60, 60))
    return im


def _pred(i: int) -> dict:
    return {
        "arch": "fim_predictor_1.0_structured_gru_motion",
        "backend": "onnx",
        "change_type": "appear" if i % 2 else "none",
        "component": "button",
        "intent": "click",
        "change_type_prob": 0.6,
        "component_prob": 0.5,
        "intent_prob": 0.4,
        "time_to_change": 0.7,
        "time_sigma": 0.2,
        "confidence": 0.5,
        "uncertainty_score": 0.4,
        "uncertainty_flag": bool(i % 4 == 0),
        "future_state": [0.1] * 8,
    }


def _drive(tracker: ShadowComparisonTracker, n: int) -> None:
    for i in range(n):
        ts = i * 0.5
        tracker.observe(ts, _img(i))
        tracker.add_prediction(ts, _img(i), _pred(i))


def test_shadow_defaults_are_bounded():
    assert DEFAULT_SHADOW_MAX_RECORDS == 256
    assert DEFAULT_SHADOW_MAX_PENDING == 256
    assert DEFAULT_SHADOW_LOG_MAX_BYTES == 10 * 1024 * 1024
    tracker = ShadowComparisonTracker()
    assert tracker.max_records == DEFAULT_SHADOW_MAX_RECORDS
    assert tracker.max_pending == DEFAULT_SHADOW_MAX_PENDING
    assert tracker.max_log_bytes == DEFAULT_SHADOW_LOG_MAX_BYTES


def test_shadow_records_bounded_but_metrics_cover_all_comparisons(tmp_path):
    log = tmp_path / "shadow.jsonl"
    full = ShadowComparisonTracker(horizon_s=1.0, max_records=1000)
    bounded = ShadowComparisonTracker(
        horizon_s=1.0, log_path=log, max_records=5, max_log_bytes=4096,
    )
    _drive(full, 40)
    _drive(bounded, 40)

    sf, sb = full.summary(), bounded.summary()
    assert sf["n_compared"] == sb["n_compared"] == 38
    assert sb["n_records_retained"] == 5
    assert sb["max_records"] == 5
    assert sb["records_trimmed"] == 33
    assert len(bounded.records) == 5
    for key in METRIC_KEYS:
        assert sb.get(key) == sf.get(key), key

    assert sb["log_truncated"] is True
    assert sb["log_skipped"] > 0
    assert 0 < sb["log_bytes_written"] <= 4096
    assert log.stat().st_size <= 4096
    assert sb["log_lines_written"] > 0
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == sb["log_lines_written"]
    assert len(lines) < sb["n_compared"]  # 达到上限后停止追加，而不是继续膨胀

    bounded.close()
    sc = bounded.summary()
    assert sc["n_records_retained"] == 0
    assert sc["n_compared"] == 38
    assert sc["change_detection_accuracy"] == sf["change_detection_accuracy"]


def test_shadow_pending_queue_is_bounded():
    tracker = ShadowComparisonTracker(horizon_s=10.0, max_pending=3)
    for i in range(10):
        tracker.add_prediction(float(i), _img(i), _pred(i))
    summary = tracker.summary()
    assert summary["n_predicted"] == 10
    assert summary["n_pending"] == 3
    assert summary["max_pending"] == 3
    assert summary["pending_dropped"] == 7
    assert summary["n_compared"] == 0


def test_shadow_long_run_memory_stays_bounded(tmp_path):
    log = tmp_path / "shadow_long.jsonl"
    tracker = ShadowComparisonTracker(
        horizon_s=0.5, log_path=log, max_records=16,
        max_log_bytes=8192, max_pending=8,
    )

    def step(i: int) -> None:
        ts = i * 0.25
        tracker.observe(ts, _img(i))
        tracker.add_prediction(ts, _img(i), _pred(i))

    for i in range(60):
        step(i)
    gc.collect()
    tracemalloc.start()
    base, _ = tracemalloc.get_traced_memory()
    for i in range(60, 660):
        step(i)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    delta = current - base

    summary = tracker.summary()
    assert summary["n_predicted"] == 660
    assert summary["n_compared"] == 658
    assert summary["n_records_retained"] == 16
    assert summary["records_trimmed"] == 642
    assert summary["log_truncated"] is True
    assert log.stat().st_size <= 8192
    assert delta < 1_000_000, f"bounded tracker grew by {delta} bytes"
    assert peak < 2_000_000, f"bounded tracker peak {peak} bytes"
