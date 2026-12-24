"""FIM Predictor 1.0 最终审查：只读、可复现的审计脚本。

用法（在仓库根目录）：
  training/.venv/bin/python training/predictor/final_audit.py \
      --out-dir training/outputs/predictor/v1_final_audit

本脚本只读取现有数据集、checkpoint 与 ONNX，不训练、不修改标签、不修改数据划分，
输出目录已存在且非空时拒绝覆盖。

检查项：
  1. 数据集：Session 重叠、历史数组/未来帧重复、历史是否静态、AX 特征与标签的直接对应；
  2. 模型：泄露 AX（训练输入）vs 全零 AX（运行时真实输入）的验证集指标对比；
  3. ONNX / PyTorch 在验证集上的逐输出数值一致性与解码一致性；
  4. 真实样本 / 空白帧 / 随机噪声上的预测与不确定性标记；
  5. 影子对比记录（records / pending / JSONL）在 P1-1 有界化后的容量、常驻内存与延迟漂移；
  6. 纯 ONNX 推理长时间运行的延迟与内存观测。

所有指标都按数据来源标注：synthetic 分数不是真实世界准确率。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_DATA = TRAINING_DIR / "data" / "predictor_mix_en"
DEFAULT_REAL = TRAINING_DIR / "data" / "predictor_real_phase3"
DEFAULT_V1_DIR = TRAINING_DIR / "outputs" / "predictor" / "v1_phase5_en"
DEFAULT_CHECKPOINT = DEFAULT_V1_DIR / "fim_predictor_v1_best.pt"
DEFAULT_ONNX = DEFAULT_V1_DIR / "fim_predictor_v1.onnx"

# AX 特征维度（与 training/synth.py::AX_LAYOUT 对齐）。
AX_LEAK_RULES = {
    "text_changed": (21, "text_change"),
    "modal_present": (22, "modal"),
    "loading_present": (23, "loading"),
    "selection_present": (25, "selection"),
}

SELECTED_METRICS = (
    "n_samples", "val_loss", "state_mse", "state_acc_tol_0.15",
    "change_type_acc", "change_type_macro_f1",
    "component_acc", "component_macro_f1",
    "intent_acc", "intent_macro_f1", "joint_acc",
    "time_mae", "ece_change_type", "ece_joint_confidence",
    "mean_confidence", "mean_uncertainty_score", "uncertainty_flag_rate",
)


def _ensure_empty_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty audit dir: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _load_records(data_dir: Path) -> list[dict[str, Any]]:
    labels = data_dir / "labels.jsonl"
    if not labels.is_file():
        raise FileNotFoundError(f"missing labels.jsonl: {labels}")
    rows: list[dict[str, Any]] = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _temporal_hash(root: Path, rec: dict[str, Any]) -> str:
    path = root / (rec.get("temporal") or rec.get("history"))
    arr = np.load(path)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _is_static_history(root: Path, rec: dict[str, Any]) -> bool:
    path = root / (rec.get("temporal") or rec.get("history"))
    arr = np.load(path)
    if arr.ndim < 1 or arr.shape[0] == 0:
        return False
    return bool(np.all(arr == arr[0]))


def _dhash(image: Image.Image) -> int:
    from predictor.build_dataset import dhash64
    return int(dhash64(image))


def _future_image_path(root: Path, rec: dict[str, Any]) -> Path:
    return root / (rec.get("future") or rec.get("frame"))


def audit_dataset(data_dir: Path, *, near_hamming: int = 4) -> dict[str, Any]:
    """只读审计 synthetic / processed 数据集。"""
    root = Path(data_dir)
    rows = _load_records(root)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in rows:
        by_split[str(rec.get("split", "unknown"))].append(rec)
    train = by_split.get("train", [])
    val = by_split.get("val", [])
    test = by_split.get("test", [])

    train_sessions = {str(r.get("session_id")) for r in train}
    val_sessions = {str(r.get("session_id")) for r in val}
    session_overlap = sorted(train_sessions & val_sessions)

    train_hashes = {_temporal_hash(root, r) for r in train}
    val_hashes = {_temporal_hash(root, r) for r in val}
    exact_history_overlap = sorted(train_hashes & val_hashes)

    static_ratio = {
        "train": round(
            sum(_is_static_history(root, r) for r in train) / max(1, len(train)), 6
        ),
        "val": round(sum(_is_static_history(root, r) for r in val) / max(1, len(val)), 6),
    }

    train_dh = [_dhash(Image.open(_future_image_path(root, r)).convert("RGB")) for r in train]
    val_dh = [_dhash(Image.open(_future_image_path(root, r)).convert("RGB")) for r in val]
    train_dh_set = set(train_dh)
    exact_future_dhash_overlap = sum(1 for h in val_dh if h in train_dh_set)
    near_future_dhash_overlap = sum(
        1 for h in val_dh if any((h ^ t).bit_count() <= near_hamming for t in train_dh_set)
    )

    # AX 特征与未来标签的对应关系（训练输入是否编码了未来状态）。
    ax_rule_accuracy: dict[str, float] = {}
    ax_positive_by_class: dict[str, dict[str, float]] = {}
    for name, (dim, expected_change) in AX_LEAK_RULES.items():
        correct = 0
        per_class: dict[str, list[float]] = defaultdict(list)
        for rec in rows:
            ax = rec.get("ax") or []
            value = float(ax[dim]) if len(ax) > dim else 0.0
            change = str((rec.get("labels") or {}).get("change_type", "unknown"))
            per_class[change].append(value)
            if (value >= 0.5) == (change == expected_change):
                correct += 1
        ax_rule_accuracy[name] = round(correct / max(1, len(rows)), 6)
        ax_positive_by_class[name] = {
            k: round(float(np.mean(v)), 3) for k, v in sorted(per_class.items())
        }

    bg_counts = Counter(str((r.get("meta") or {}).get("bg", "unknown")) for r in rows)
    return {
        "data_dir": str(root),
        "n_total": len(rows),
        "splits": {k: len(v) for k, v in sorted(by_split.items())},
        "source_label_counts": dict(Counter(
            f"source={r.get('source')}|label_source={r.get('label_source')}" for r in rows
        )),
        "sessions_total": len({str(r.get("session_id")) for r in rows}),
        "train_sessions": len(train_sessions),
        "val_sessions": len(val_sessions),
        "session_overlap_train_val": session_overlap,
        "exact_history_hash_overlap_train_val": len(exact_history_overlap),
        "unique_history_hashes": {"train": len(train_hashes), "val": len(val_hashes)},
        "all_8_history_frames_identical_ratio": static_ratio,
        "future_frame_dhash_overlap": {
            "exact": exact_future_dhash_overlap,
            "near_le_hamming": near_future_dhash_overlap,
            "near_hamming": near_hamming,
            "val_total": len(val_dh),
        },
        "ax_feature_label_rule_accuracy": ax_rule_accuracy,
        "ax_feature_mean_by_change_type": ax_positive_by_class,
        "bg_counts": dict(bg_counts),
        "real_bg_ratio": round(bg_counts.get("real", 0) / max(1, len(rows)), 6),
        "notes": [
            "train/val session_ids 在 synthetic 数据中每个样本都是独立 session_id，"
            "Session 级划分检查会通过，但不代表场景/背景隔离。",
            "all_8_history_frames_identical_ratio=1.0 表示输入历史帧完全没有时间变化，"
            "模型无法学习真实时序动态。",
            "ax_feature_label_rule_accuracy 接近 1.0 表示输入 AX 特征可直接决定未来标签，"
            "属于标签泄漏（synthetic 训练使用 rec['ax']，运行时使用全零 UI 特征）。",
        ],
    }


def evaluate_checkpoint(
    checkpoint: Path,
    data_dir: Path,
    *,
    split: str = "val",
    batch_size: int = 64,
    threads: int = 2,
) -> dict[str, Any]:
    """对比“泄露 AX 输入”与“运行时全零 AX 输入”的验证集指标。"""
    import torch
    from torch.utils.data import DataLoader
    from predictor.dataset_v1 import PredictorV1Dataset
    from predictor.model_v1 import load_checkpoint
    from predictor.train_v1 import evaluate

    torch.set_num_threads(int(threads))
    model, _meta = load_checkpoint(checkpoint)
    out: dict[str, Any] = {"checkpoint": str(checkpoint), "data_dir": str(data_dir), "split": split}
    for label, use_ui in (("with_ax_input", True), ("runtime_zeros_ax", False)):
        ds = PredictorV1Dataset(data_dir, split=split, use_ui=use_ui)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        metrics = evaluate(model, loader)
        out[label] = {k: metrics.get(k) for k in SELECTED_METRICS}
    return out


def check_onnx_parity(
    checkpoint: Path,
    onnx_path: Path,
    data_dir: Path,
    *,
    split: str = "val",
    use_ui: bool = False,
    max_samples: int | None = None,
    uncertainty_threshold: float = 0.55,
) -> dict[str, Any]:
    """在真实验证样本上比较 PyTorch 与 ONNX 的 7 个原始输出及运行时解码结果。"""
    import onnxruntime as ort
    import torch
    from predictor.dataset_v1 import PredictorV1Dataset
    from predictor.model_v1 import compute_uncertainty, load_checkpoint
    from predictor.onnx_v1 import ONNX_OUTPUT_NAMES
    from runtime.fim_predictor_v1 import decode_onnx_outputs

    model, _ = load_checkpoint(checkpoint)
    model.eval()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    ds = PredictorV1Dataset(data_dir, split=split, use_ui=use_ui)
    n = len(ds) if max_samples is None else min(len(ds), int(max_samples))
    raw_max = {k: 0.0 for k in ONNX_OUTPUT_NAMES}
    dec_max = {k: 0.0 for k in (
        "future_state", "confidence", "uncertainty_score", "time_to_change", "time_sigma"
    )}
    agree = {k: 0 for k in ("change", "component", "intent", "uncertainty_flag")}
    for i in range(n):
        b = ds[i]
        history = b["history"].unsqueeze(0)
        dt = b["dt"].reshape(1)
        ui = b["ui_state"].unsqueeze(0)
        with torch.no_grad():
            out = model(history, dt=dt, ui_state=ui)
            un = compute_uncertainty(
                out["change_type"], out["component"], out["intent"],
                out["time"], out["time_sigma"], out["confidence_logit"],
                threshold=uncertainty_threshold,
            )
        np_inputs = {
            "history": history.numpy().astype(np.float32),
            "dt": dt.numpy().astype(np.float32),
            "ui_state": ui.numpy().astype(np.float32),
        }
        onnx_out = sess.run(ONNX_OUTPUT_NAMES, np_inputs)
        torch_out = (
            out["future_state"], out["change_type"], out["component"],
            out["intent"], out["time"], out["time_sigma"], out["confidence_logit"],
        )
        for name, t, o in zip(ONNX_OUTPUT_NAMES, torch_out, onnx_out):
            raw_max[name] = max(raw_max[name], float(np.max(np.abs(t.numpy() - o))))
        dec = decode_onnx_outputs(onnx_out, threshold=uncertainty_threshold)
        dec_max["future_state"] = max(
            dec_max["future_state"],
            float(np.max(np.abs(dec["future_state"] - out["future_state"][0].numpy()))),
        )
        dec_max["confidence"] = max(
            dec_max["confidence"], abs(dec["confidence"] - float(un["confidence"][0]))
        )
        dec_max["uncertainty_score"] = max(
            dec_max["uncertainty_score"],
            abs(dec["uncertainty_score"] - float(un["uncertainty_score"][0])),
        )
        dec_max["time_to_change"] = max(
            dec_max["time_to_change"], abs(dec["time_to_change"] - float(out["time"][0]))
        )
        dec_max["time_sigma"] = max(
            dec_max["time_sigma"], abs(dec["time_sigma"] - float(out["time_sigma"][0]))
        )
        agree["change"] += int(dec["change_type_idx"] == int(out["change_type"].argmax(-1)[0]))
        agree["component"] += int(dec["component_idx"] == int(out["component"].argmax(-1)[0]))
        agree["intent"] += int(dec["intent_idx"] == int(out["intent"].argmax(-1)[0]))
        agree["uncertainty_flag"] += int(dec["uncertainty_flag"] == bool(un["uncertainty_flag"][0]))
    return {
        "n_samples": n,
        "use_ui": bool(use_ui),
        "raw_max_abs_diff": {k: round(v, 9) for k, v in raw_max.items()},
        "raw_max_abs_diff_overall": round(max(raw_max.values()), 9),
        "decoded_max_abs_diff": {k: round(v, 9) for k, v in dec_max.items()},
        "decoded_agreement": {k: f"{v}/{n}" for k, v in agree.items()},
        "all_decoded_agree": all(v == n for v in agree.values()),
    }


def _probe_fields(res: dict[str, Any] | None) -> dict[str, Any]:
    res = res or {}
    keys = (
        "arch", "backend", "change_type", "component", "intent",
        "change_type_prob", "component_prob", "intent_prob",
        "time_to_change", "confidence", "uncertainty_score",
        "uncertainty_flag", "shadow_mode", "authority", "may_execute",
        "requires_policy_review", "latency_ms",
    )
    return {k: res.get(k) for k in keys}


def probe_runtime(
    checkpoint: Path, onnx_path: Path, real_dir: Path | None
) -> dict[str, Any]:
    """在真实历史帧 / 重复帧 / 空白帧 / 随机噪声上探测运行时输出。"""
    from runtime.fim_predictor_v1 import V1PredictorRuntime, format_future_v1

    out: dict[str, Any] = {}
    if real_dir is not None:
        labels = Path(real_dir) / "labels.jsonl"
        if labels.is_file():
            rec = json.loads(labels.read_text(encoding="utf-8").splitlines()[0])
            root = Path(real_dir)
            hist = np.load(root / rec["history"])
            rt = V1PredictorRuntime(checkpoint=checkpoint, onnx_path=onnx_path, backend="onnx")
            res = None
            for i in range(hist.shape[0]):
                res = rt.observe(
                    Image.fromarray(hist[i]).convert("RGB"), ts=100.0 + i * 0.2
                )
            out["real_weak_label_sample"] = {
                "sample_id": rec.get("id"),
                "label_source": rec.get("label_source"),
                "true_future_change_type": (rec.get("labels") or {}).get("future_change_type"),
                "true_future_intent": (rec.get("labels") or {}).get("future_intent"),
                "prediction": _probe_fields(res),
                "formatted_summary": format_future_v1(res),
            }
            frame = Image.open(root / rec["frame"]).convert("RGB")
            rt2 = V1PredictorRuntime(checkpoint=checkpoint, onnx_path=onnx_path, backend="onnx")
            res2 = None
            for i in range(10):
                res2 = rt2.observe(frame, ts=200.0 + i * 0.5)
            out["repeated_real_frame"] = _probe_fields(res2)

    rng = np.random.default_rng(0)
    rt_noise = V1PredictorRuntime(checkpoint=checkpoint, onnx_path=onnx_path, backend="onnx")
    res_noise = None
    for i in range(10):
        arr = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
        res_noise = rt_noise.observe(Image.fromarray(arr), ts=300.0 + i * 0.5)
    out["random_noise"] = _probe_fields(res_noise)

    rt_blank = V1PredictorRuntime(checkpoint=checkpoint, onnx_path=onnx_path, backend="onnx")
    res_blank = None
    for i in range(10):
        res_blank = rt_blank.observe(
            Image.new("RGB", (320, 200), (128, 128, 128)), ts=400.0 + i * 0.5
        )
    out["blank_gray"] = _probe_fields(res_blank)
    return out


def _make_probe_image(i: int) -> Image.Image:
    img = Image.new("RGB", (320, 200), (40, 60, 80))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20 + (i % 200), 50, 60 + (i % 200), 90), fill=(200, 180, 50))
    draw.text((10, 10), f"frame {i}", fill=(240, 240, 240))
    return img


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return float(ordered[idx])


def shadow_memory_audit(
    checkpoint: Path,
    onnx_path: Path,
    *,
    n_observations: int = 2000,
    ts_step_s: float = 0.5,
    projected_fps: tuple[int, ...] = (2, 5, 30),
    max_records: int | None = None,
    max_log_bytes: int | None = None,
    max_pending: int | None = None,
) -> dict[str, Any]:
    """量化有界影子记录（records / pending / JSONL）的占用与 observe 延迟漂移。"""
    from runtime.fim_predictor_v1 import (
        DEFAULT_SHADOW_LOG_MAX_BYTES,
        DEFAULT_SHADOW_MAX_PENDING,
        DEFAULT_SHADOW_MAX_RECORDS,
        V1PredictorRuntime,
    )

    mr = DEFAULT_SHADOW_MAX_RECORDS if max_records is None else int(max_records)
    ml = DEFAULT_SHADOW_LOG_MAX_BYTES if max_log_bytes is None else int(max_log_bytes)
    mp = DEFAULT_SHADOW_MAX_PENDING if max_pending is None else int(max_pending)
    with tempfile.TemporaryDirectory(prefix="fim_audit_shadow_") as tmp:
        log_path = Path(tmp) / "shadow.jsonl"
        rt = V1PredictorRuntime(
            checkpoint=checkpoint, onnx_path=onnx_path, backend="onnx",
            shadow_log_path=log_path,
            shadow_max_records=mr,
            shadow_log_max_bytes=ml,
            shadow_max_pending=mp,
        )
        for i in range(10):
            rt.observe(_make_probe_image(i), ts=i * ts_step_s)
        gc.collect()
        tracemalloc.start()
        first: list[float] = []
        last: list[float] = []
        n = int(n_observations)
        for i in range(n):
            t0 = time.perf_counter()
            rt.observe(_make_probe_image(i + 11), ts=(i + 11) * ts_step_s)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if i < 500:
                first.append(dt_ms)
            if i >= n - 500:
                last.append(dt_ms)
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        tracker = rt.tracker
        n_records = len(tracker.records)
        total_compared = tracker.n_compared
        records_trimmed = tracker.records_trimmed
        max_records_actual = tracker.max_records
        log_bytes = log_path.stat().st_size if log_path.is_file() else 0
        log_lines_written = tracker.log_lines_written
        log_skipped = tracker.log_skipped
        log_truncated = tracker.log_truncated
        log_max_bytes_actual = tracker.max_log_bytes
        pending_dropped = tracker.pending_dropped
        n_pending = len(tracker._pending)  # noqa: SLF001 - read-only audit
        rt.close()
    per_record = current_bytes / max(1, n_records)
    log_per_record = log_bytes / max(1, log_lines_written)
    projections = {}
    for fps in projected_fps:
        for hours in (1, 24):
            count = fps * 3600 * hours
            projected_retained = min(count, max_records_actual)
            projected_log_bytes = count * log_per_record
            if log_max_bytes_actual > 0:
                projected_log_bytes = min(projected_log_bytes, float(log_max_bytes_actual))
            projections[f"{fps}fps_{hours}h"] = {
                "comparisons": count,
                "retained_records_mb": round(projected_retained * per_record / 1e6, 2),
                "jsonl_log_mb": round(projected_log_bytes / 1e6, 2),
            }
    records_bounded = n_records <= max_records_actual
    log_bounded = (
        log_max_bytes_actual <= 0 or log_bytes <= log_max_bytes_actual
    )
    return {
        "n_observations": n,
        "n_compared_total": total_compared,
        "n_records_retained": n_records,
        "max_records": max_records_actual,
        "records_trimmed": records_trimmed,
        "records_bounded": records_bounded,
        "n_pending": n_pending,
        "max_pending": tracker.max_pending,
        "pending_dropped": pending_dropped,
        "tracemalloc_current_mb": round(current_bytes / 1e6, 3),
        "tracemalloc_peak_mb": round(peak_bytes / 1e6, 3),
        "retained_bytes_per_record": round(per_record, 1),
        "jsonl_bytes": log_bytes,
        "jsonl_bytes_per_record": round(log_per_record, 1),
        "log_lines_written": log_lines_written,
        "log_skipped": log_skipped,
        "log_truncated": log_truncated,
        "log_max_bytes": log_max_bytes_actual,
        "log_bounded": log_bounded,
        "observe_ms_first500_p50_p95": [
            round(_pct(first, 0.5), 3), round(_pct(first, 0.95), 3)
        ],
        "observe_ms_last500_p50_p95": [
            round(_pct(last, 0.5), 3), round(_pct(last, 0.95), 3)
        ],
        "projection": projections,
        "note": (
            "P1-1 fix: tracker.records is a bounded deque(maxlen=max_records); full metrics "
            "are aggregated via counters over all comparisons; pending queue is bounded; "
            "JSONL stops appending at log_max_bytes without deleting or overwriting existing "
            "log lines. Projection uses measured bounded per-record bytes and the log cap; "
            "it is still a linear estimate, not a real-world accuracy claim."
        ),
    }

def inference_stability_audit(
    onnx_path: Path, *, iters: int = 3000, threads: int = 1
) -> dict[str, Any]:
    """纯 ONNX 推理循环：观察延迟漂移与进程 RSS / Python 分配变化。"""
    import onnxruntime as ort
    from runtime.fim_predictor_v1 import ONNX_OUTPUT_NAMES

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    inputs = {
        "history": np.zeros((1, 8, 64, 64), dtype=np.float32),
        "dt": np.ones((1,), dtype=np.float32),
        "ui_state": np.zeros((1, 48), dtype=np.float32),
    }
    for _ in range(50):
        sess.run(ONNX_OUTPUT_NAMES, inputs)
    gc.collect()
    rss_before = _rss_mb()
    tracemalloc.start()
    lat: list[float] = []
    for _ in range(int(iters)):
        t0 = time.perf_counter()
        sess.run(ONNX_OUTPUT_NAMES, inputs)
        lat.append((time.perf_counter() - t0) * 1000.0)
    py_cur, _py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.collect()
    rss_after = _rss_mb()
    return {
        "iters": int(iters),
        "rss_before_mb": round(rss_before, 2) if rss_before is not None else None,
        "rss_after_mb": round(rss_after, 2) if rss_after is not None else None,
        "rss_delta_mb": (
            round(rss_after - rss_before, 2)
            if rss_before is not None and rss_after is not None else None
        ),
        "python_tracemalloc_delta_kb": round(py_cur / 1e3, 2),
        "first500_p50_p95_ms": [
            round(_pct(lat[:500], 0.5), 4), round(_pct(lat[:500], 0.95), 4)
        ] if lat else [0.0, 0.0],
        "last500_p50_p95_ms": [
            round(_pct(lat[-500:], 0.5), 4), round(_pct(lat[-500:], 0.95), 4)
        ] if lat else [0.0, 0.0],
        "note": "macOS RSS 会受页回收/压缩影响，非单调；这里只报告观察值，不据此宣称无泄漏。",
    }


def _rss_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, timeout=2
        ).strip()
        return float(out.split()[0]) / 1024.0
    except Exception:
        return None


def _render_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset_audit"]
    ev = report["checkpoint_eval"]
    par = report["onnx_parity"]
    probe = report["runtime_probe"]
    mem = report["shadow_memory"]
    inf = report["inference_stability"]
    lines = [
        "# FIM Predictor 1.0 最终审查（自动审计摘要）",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 数据集：`{ds['data_dir']}`",
        f"- checkpoint：`{ev['checkpoint']}`",
        "",
        "## 结论",
        "",
        f"- 是否建议直接作为真实世界未来预测发布：**否（NO-GO，保持影子模式）**",
        f"- 主要阻断项：AX 标签泄漏、历史帧 100% 静态、运行时未训练分布、影子记录内存无上限。",
        "",
        "## 1. 数据集",
        "",
        f"- 样本划分：`{ds['splits']}`；来源：`{ds['source_label_counts']}`",
        f"- train/val session 重叠：`{ds['session_overlap_train_val']}`"
        f"（train sessions={ds['train_sessions']}，val sessions={ds['val_sessions']}）",
        f"- 历史数组精确 hash 重叠：`{ds['exact_history_hash_overlap_train_val']}`",
        f"- 8 帧历史全相同比例：`{ds['all_8_history_frames_identical_ratio']}`",
        f"- 未来帧 dHash 重叠：`{ds['future_frame_dhash_overlap']}`",
        f"- AX 特征直接决定标签的规则准确率：`{ds['ax_feature_label_rule_accuracy']}`",
        "",
        "## 2. 验证集：泄露 AX vs 运行时全零 AX",
        "",
        "| 指标 | with_ax_input | runtime_zeros_ax |",
        "|---|---:|---:|",
    ]
    for k in SELECTED_METRICS:
        lines.append(f"| {k} | {ev['with_ax_input'].get(k)} | {ev['runtime_zeros_ax'].get(k)} |")
    lines += [
        "",
        "## 3. ONNX / PyTorch 一致性",
        "",
        f"- 样本数：{par['n_samples']}（use_ui={par['use_ui']}）",
        f"- 原始输出最大绝对差：`{par['raw_max_abs_diff_overall']}`",
        f"- 解码后最大绝对差：`{par['decoded_max_abs_diff']}`",
        f"- 一致率：`{par['decoded_agreement']}`",
        "",
        "## 4. 真实样本 / OOD 探测",
        "",
    ]
    for key, value in probe.items():
        if key == "real_weak_label_sample":
            lines.append(
                f"- 真实样本 `{value['sample_id']}`（真值 {value['true_future_change_type']} / "
                f"{value['true_future_intent']}，来源 {value['label_source']}）："
                f"预测 `{value['prediction']['change_type']}/{value['prediction']['component']}/"
                f"{value['prediction']['intent']}`，conf={value['prediction']['confidence']}，"
                f"unc={value['prediction']['uncertainty_score']}，"
                f"flag={value['prediction']['uncertainty_flag']}"
            )
            lines.append(f"  - `{value['formatted_summary']}`")
        else:
            lines.append(
                f"- `{key}`：{value.get('change_type')}/{value.get('component')}/"
                f"{value.get('intent')} conf={value.get('confidence')} "
                f"unc={value.get('uncertainty_score')} flag={value.get('uncertainty_flag')}"
            )
    lines += [
        "",
        "## 5. 影子记录内存（P1-1 有界化后）",
        "",
        f"- 观测 {mem['n_observations']} 次 → 对比 {mem['n_compared_total']} 次，"
        f"内存 records={mem['n_records_retained']}/{mem['max_records']}（已裁剪 {mem['records_trimmed']} 条），"
        f"pending={mem['n_pending']}/{mem['max_pending']}（丢弃 {mem['pending_dropped']}）",
        f"- tracemalloc 常驻 {mem['tracemalloc_current_mb']} MB（峰值 {mem['tracemalloc_peak_mb']} MB，"
        f"单条保留记录约 {mem['retained_bytes_per_record']} 字节）",
        f"- JSONL {mem['jsonl_bytes']}/{mem['log_max_bytes']} 字节（已写 {mem['log_lines_written']} 行，"
        f"跳过 {mem['log_skipped']}，truncated={mem['log_truncated']}，"
        f"约 {mem['jsonl_bytes_per_record']} 字节/行）；records_bounded={mem['records_bounded']}，"
        f"log_bounded={mem['log_bounded']}",
        f"- observe 延迟 first500 p50/p95={mem['observe_ms_first500_p50_p95']} ms，"
        f"last500={mem['observe_ms_last500_p50_p95']} ms",
        f"- 有界容量投影（不是线性无界增长）：{json.dumps(mem['projection'], ensure_ascii=False)}",
        "",
        "## 6. 纯 ONNX 推理稳定性",
        "",
        f"- {inf['iters']} 次：RSS {inf['rss_before_mb']} → {inf['rss_after_mb']} MB"
        f"（delta {inf['rss_delta_mb']} MB），Python 分配 {inf['python_tracemalloc_delta_kb']} KB",
        f"- 延迟 first500 p50/p95={inf['first500_p50_p95_ms']} ms，"
        f"last500={inf['last500_p50_p95_ms']} ms",
        "",
        "> 说明：所有 synthetic 数字仅用于审查模型实现缺陷，不是真实世界准确率。",
    ]
    return "\n".join(lines) + "\n"


def run_audit(
    *,
    data_dir: Path,
    real_dir: Path | None,
    checkpoint: Path,
    onnx_path: Path,
    out_dir: Path,
    max_parity_samples: int | None = None,
    shadow_observations: int = 2000,
    inference_iters: int = 3000,
) -> dict[str, Any]:
    out = Path(out_dir)
    _ensure_empty_dir(out)
    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_source_note": (
            "dataset audit uses synthetic predictor_mix_en unless stated; synthetic metrics "
            "are NOT real-world accuracy"
        ),
        "dataset_audit": audit_dataset(data_dir),
        "checkpoint_eval": evaluate_checkpoint(checkpoint, data_dir),
        "onnx_parity": check_onnx_parity(
            checkpoint, onnx_path, data_dir, max_samples=max_parity_samples
        ),
        "runtime_probe": probe_runtime(checkpoint, onnx_path, real_dir),
        "shadow_memory": shadow_memory_audit(
            checkpoint, onnx_path, n_observations=shadow_observations
        ),
        "inference_stability": inference_stability_audit(
            onnx_path, iters=inference_iters
        ),
    }
    (out / "final_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "final_audit.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FIM Predictor 1.0 final review audit (read-only)")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA))
    p.add_argument("--real-dir", default=str(DEFAULT_REAL))
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--onnx", default=str(DEFAULT_ONNX))
    p.add_argument("--out-dir", default=str(DEFAULT_V1_DIR.parent / "v1_final_audit"))
    p.add_argument("--max-parity-samples", type=int, default=None)
    p.add_argument("--shadow-observations", type=int, default=2000)
    p.add_argument("--inference-iters", type=int, default=3000)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_audit(
        data_dir=Path(args.data_dir),
        real_dir=Path(args.real_dir) if args.real_dir else None,
        checkpoint=Path(args.checkpoint),
        onnx_path=Path(args.onnx),
        out_dir=Path(args.out_dir),
        max_parity_samples=args.max_parity_samples,
        shadow_observations=args.shadow_observations,
        inference_iters=args.inference_iters,
    )
    ds = report["dataset_audit"]
    ev = report["checkpoint_eval"]
    print(json.dumps({
        "out_dir": str(Path(args.out_dir).resolve()),
        "splits": ds["splits"],
        "all_8_history_identical": ds["all_8_history_frames_identical_ratio"],
        "future_dhash_overlap": ds["future_frame_dhash_overlap"],
        "ax_rule_accuracy": ds["ax_feature_label_rule_accuracy"],
        "val_joint_with_ax": ev["with_ax_input"]["joint_acc"],
        "val_joint_zeros_ax": ev["runtime_zeros_ax"]["joint_acc"],
        "val_ece_joint_zeros_ax": ev["runtime_zeros_ax"]["ece_joint_confidence"],
        "val_conf_zeros_ax": ev["runtime_zeros_ax"]["mean_confidence"],
        "onnx_parity": report["onnx_parity"]["decoded_agreement"],
        "shadow_records": report["shadow_memory"]["n_records_retained"],
        "shadow_records_cap": report["shadow_memory"]["max_records"],
        "shadow_records_trimmed": report["shadow_memory"]["records_trimmed"],
        "shadow_compared_total": report["shadow_memory"]["n_compared_total"],
        "shadow_log_truncated": report["shadow_memory"]["log_truncated"],
        "shadow_retained_mb": report["shadow_memory"]["tracemalloc_current_mb"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())