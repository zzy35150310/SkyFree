"""阶段六：FIM Predictor 1.0 独立真实桌面评测系统（Shadow / 离线评测）。

输入：真实桌面 processed 数据集（如阶段三 toolchain 产出的 `predictor_real_phase3` 或
独立录制的真实测试 Session 经 `build_dataset.py` 处理后的目录），只默认评测
`source=real_desktop` 样本；`label_source=human` 与 `weak_label` 分组分别统计。
输出：benchmark.json / benchmark.md / confusion_matrix.json / error_samples.json /
error_report.md / performance.json / performance_report.md。

诚实性约束：
  * 如果真实样本数不足（如仅 1 条弱标注样本），报告会明确标记 `insufficient_data=true`，
    所有指标只用于验证评测流程，不构成可信的真实世界准确率结论。
  * 不修改任何标签或数据划分；不编造人工标签。
  * 持续资源测试只运行推理，不控制鼠标键盘（Shadow Mode 原则）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.model_v1 import (  # noqa: E402
    DEFAULT_UNCERTAINTY_THRESHOLD,
    NUM_CHANGE,
    NUM_COMPONENT,
    NUM_INTENT,
    STATE_FEATURE_NAMES,
    StructuredFIMPredictor,
    UI_DIM,
    compute_uncertainty,
    count_parameters,
    load_checkpoint,
)
from predictor.onnx_v1 import ONNX_OUTPUT_NAMES  # noqa: E402
from predictor.structured_state import structured_state_target  # noqa: E402
from predictor.train_v1 import (  # noqa: E402
    _core_metrics,
    expected_calibration_error,
    macro_f1,
    torch_latency_ms,
)
from synth import CHANGE_TO_IDX, CHANGE_TYPES, COMPONENT_TO_IDX, COMPONENTS, INTENT_TO_IDX, INTENTS  # noqa: E402

MIN_RELIABLE_SAMPLES = 20
DEFAULT_RESOURCE_SECONDS = 3.0


def _norm_history(arr: np.ndarray) -> np.ndarray:
    return ((arr.astype(np.float32) / 255.0) - 0.5) / 0.5


def _load_records(data_dirs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in data_dirs:
        labels = root / "labels.jsonl"
        if not labels.is_file():
            raise FileNotFoundError(f"missing labels.jsonl in {root}")
        for line in labels.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["_root"] = str(root)
            rows.append(rec)
    return rows


def _select_real_records(rows: list[dict[str, Any]], include_synthetic: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in rows:
        source = rec.get("source")
        if not include_synthetic and source != "real_desktop":
            continue
        out.append(rec)
    return out


def _load_sample(rec: dict[str, Any]) -> dict[str, Any]:
    root = Path(rec["_root"])
    hist = np.load(root / rec["history"])
    if hist.shape != (8, 64, 64):
        raise ValueError(f"unexpected history shape {hist.shape} for {rec.get('id')}")
    frame_path = root / rec["frame"]
    future_path = root / rec["future"]
    frame = Image.open(frame_path).convert("RGB")
    future = Image.open(future_path).convert("RGB")
    labels = rec.get("labels") or {}
    meta = rec.get("meta") or {}
    change_name = str(labels.get("future_change_type", "none"))
    comp_name = str(labels.get("future_component", "unknown"))
    intent_name = str(labels.get("future_intent", "idle"))
    if "labels_idx" in rec:
        c_idx = int(rec["labels_idx"]["change_type"])
        comp_idx = int(rec["labels_idx"]["component"])
        intent_idx = int(rec["labels_idx"]["intent"])
    else:
        c_idx = CHANGE_TO_IDX.get(change_name, 0)
        comp_idx = COMPONENT_TO_IDX.get(comp_name, len(COMPONENTS) - 1)
        intent_idx = INTENT_TO_IDX.get(intent_name, 0)
    time_true = float(meta.get("time_to_change", labels.get("time_to_change", 1.0)))
    dt = float(rec.get("dt_seconds", meta.get("dt_seconds", 1.0)))
    state_target = structured_state_target(hist[-1], future)
    return {
        "id": rec.get("id"),
        "session_id": rec.get("session_id"),
        "split": rec.get("split"),
        "source": rec.get("source"),
        "label_source": rec.get("label_source"),
        "label_confidence": rec.get("label_confidence"),
        "app": meta.get("app", rec.get("app", "unknown")) or "unknown",
        "scenario": meta.get("scenario", rec.get("scenario", "unknown")) or "unknown",
        "frame_path": str(frame_path),
        "future_path": str(future_path),
        "history": hist,
        "dt": dt,
        "ui_state": np.zeros(UI_DIM, dtype=np.float32),
        "state_target": state_target,
        "change_idx": c_idx,
        "component_idx": comp_idx,
        "intent_idx": intent_idx,
        "change_name": change_name,
        "component_name": comp_name,
        "intent_name": intent_name,
        "time_true": time_true,
    }


def _predict_all(
    model: StructuredFIMPredictor,
    samples: list[dict[str, Any]],
    sess: Any,
    *,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> dict[str, Any]:
    """同时跑 PyTorch 与 ONNX（若提供 sess），返回逐样本预测与最大输出差。"""
    torch_outputs: list[dict[str, Any]] = []
    max_parity_diff = 0.0
    for s in samples:
        history = torch.from_numpy(_norm_history(s["history"]).copy()).unsqueeze(0)
        dt_t = torch.tensor([s["dt"]], dtype=torch.float32)
        ui_t = torch.from_numpy(s["ui_state"].copy()).unsqueeze(0)
        with torch.no_grad():
            out = model(history, dt=dt_t, ui_state=ui_t)
        p_change = torch.softmax(out["change_type"], dim=-1)[0]
        p_comp = torch.softmax(out["component"], dim=-1)[0]
        p_intent = torch.softmax(out["intent"], dim=-1)[0]
        un = compute_uncertainty(
            out["change_type"], out["component"], out["intent"],
            out["time"], out["time_sigma"], out["confidence_logit"],
            threshold=uncertainty_threshold,
        )
        item = {
            "state_pred": out["future_state"][0].numpy().astype(np.float32),
            "change_prob": p_change.numpy().astype(np.float32),
            "component_prob": p_comp.numpy().astype(np.float32),
            "intent_prob": p_intent.numpy().astype(np.float32),
            "time_pred": float(out["time"][0]),
            "time_sigma": float(out["time_sigma"][0]),
            "confidence": float(un["confidence"][0]),
            "uncertainty_score": float(un["uncertainty_score"][0]),
            "uncertainty_flag": bool(un["uncertainty_flag"][0]),
            "event_entropy": float(un["event_entropy"][0]),
        }
        if sess is not None:
            np_inputs = {
                "history": history.numpy().astype(np.float32),
                "dt": np.array([s["dt"]], dtype=np.float32),
                "ui_state": s["ui_state"][None, :].astype(np.float32),
            }
            onnx_outs = sess.run(ONNX_OUTPUT_NAMES, np_inputs)
            for name, t in zip(ONNX_OUTPUT_NAMES, (
                out["future_state"], out["change_type"], out["component"],
                out["intent"], out["time"], out["time_sigma"], out["confidence_logit"],
            )):
                idx = ONNX_OUTPUT_NAMES.index(name)
                max_parity_diff = max(
                    max_parity_diff,
                    float(np.max(np.abs(t.numpy() - onnx_outs[idx]))),
                )
            item["onnx_state_pred"] = onnx_outs[0][0].astype(np.float32)
            item["onnx_change_pred"] = int(np.argmax(onnx_outs[1][0]))
            item["onnx_time_pred"] = float(onnx_outs[4][0])
        torch_outputs.append(item)
    return {"items": torch_outputs, "max_torch_onnx_abs_diff": round(max_parity_diff, 9)}


def per_class_false_positive_rates(
    preds: np.ndarray, targets: np.ndarray, class_names: list[str]
) -> dict[str, dict[str, Any]]:
    """one-vs-rest 每类误报率：FPR = FP/(FP+TN)，FDR = FP/(TP+FP)。"""
    result: dict[str, dict[str, Any]] = {}
    n = len(targets)
    for idx, name in enumerate(class_names):
        pred_pos = preds == idx
        true_pos = targets == idx
        tp = int(np.sum(pred_pos & true_pos))
        fp = int(np.sum(pred_pos & ~true_pos))
        fn = int(np.sum(~pred_pos & true_pos))
        tn = int(np.sum(~pred_pos & ~true_pos))
        result[name] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_positive_rate": round(fp / (fp + tn), 6) if (fp + tn) else None,
            "false_discovery_rate": round(fp / (fp + tp), 6) if (fp + tp) else None,
            "support": int(np.sum(true_pos)),
            "predicted_count": int(np.sum(pred_pos)),
        }
    assert sum(v["support"] for v in result.values()) == n
    return result


def confusion_matrix(preds: np.ndarray, targets: np.ndarray, n_classes: int) -> list[list[int]]:
    mat = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(targets, preds):
        if 0 <= int(t) < n_classes and 0 <= int(p) < n_classes:
            mat[int(t), int(p)] += 1
    return mat.tolist()


def _group_metrics(
    samples: list[dict[str, Any]], items: list[dict[str, Any]]
) -> dict[str, Any]:
    if not samples:
        return {"n_samples": 0, "status": "no_samples"}
    state_pred = np.stack([it["state_pred"] for it in items], axis=0)
    state_target = np.stack([s["state_target"] for s in samples], axis=0)
    pred_c = np.array([int(np.argmax(it["change_prob"])) for it in items])
    pred_comp = np.array([int(np.argmax(it["component_prob"])) for it in items])
    pred_i = np.array([int(np.argmax(it["intent_prob"])) for it in items])
    true_c = np.array([s["change_idx"] for s in samples])
    true_comp = np.array([s["component_idx"] for s in samples])
    true_i = np.array([s["intent_idx"] for s in samples])
    time_pred = np.array([it["time_pred"] for it in items], dtype=np.float32)
    time_true = np.array([s["time_true"] for s in samples], dtype=np.float32)
    conf_change = np.array([float(np.max(it["change_prob"])) for it in items], dtype=np.float32)
    conf_joint = np.array([it["confidence"] for it in items], dtype=np.float32)
    joint_ok = (pred_c == true_c) & (pred_comp == true_comp) & (pred_i == true_i)
    metrics = _core_metrics(
        state_pred, state_target, pred_c, true_c, pred_comp, true_comp,
        pred_i, true_i, time_pred, time_true,
    )
    metrics.update({
        "ece_change_type": round(expected_calibration_error(conf_change, pred_c == true_c), 6),
        "ece_joint_confidence": round(expected_calibration_error(conf_joint, joint_ok), 6),
        "mean_confidence": round(float(np.mean(conf_joint)), 6),
        "uncertainty_flag_rate": round(float(np.mean([it["uncertainty_flag"] for it in items])), 6),
        "mean_uncertainty_score": round(float(np.mean([it["uncertainty_score"] for it in items])), 6),
        "false_positive_by_change_type": per_class_false_positive_rates(pred_c, true_c, CHANGE_TYPES),
        "false_positive_by_component": per_class_false_positive_rates(pred_comp, true_comp, COMPONENTS),
        "false_positive_by_intent": per_class_false_positive_rates(pred_i, true_i, INTENTS),
    })
    return metrics


def lead_time_metrics(samples: list[dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    """预测提前量：对真实发生变化的样本（label != none），记录真实变化时间与模型输出时间差。"""
    if not samples:
        return {"status": "no_samples"}
    pred_c = np.array([int(np.argmax(it["change_prob"])) for it in items])
    pred_comp = np.array([int(np.argmax(it["component_prob"])) for it in items])
    pred_i = np.array([int(np.argmax(it["intent_prob"])) for it in items])
    true_c = np.array([s["change_idx"] for s in samples])
    true_comp = np.array([s["component_idx"] for s in samples])
    true_i = np.array([s["intent_idx"] for s in samples])
    time_pred = np.array([it["time_pred"] for it in items], dtype=np.float32)
    time_true = np.array([s["time_true"] for s in samples], dtype=np.float32)
    none_idx = CHANGE_TO_IDX["none"]
    pos = true_c != none_idx
    neg = ~pos
    out: dict[str, Any] = {
        "definition": "positive = true change_type != none; true time = time_to_change of the "
                      "future weak/human label; predicted time = model time head (softplus, s); "
                      "lead_error = predicted - true (negative = early / positive = late)",
        "n_positive_change": int(np.sum(pos)),
        "n_no_change": int(np.sum(neg)),
    }
    if np.any(pos):
        detected_any = pred_c[pos] != none_idx
        correct_detect = pred_c[pos] == true_c[pos]
        signed = time_pred[pos] - time_true[pos]
        out.update({
            "mean_true_change_time_s": round(float(np.mean(time_true[pos])), 6),
            "mean_predicted_time_positive_s": round(float(np.mean(time_pred[pos])), 6),
            "mean_lead_error_s": round(float(np.mean(signed)), 6),
            "mean_abs_lead_error_s": round(float(np.mean(np.abs(signed))), 6),
            "detection_rate_predicted_any_change": round(float(np.mean(detected_any)), 6),
            "detection_rate_exact_change_class": round(float(np.mean(correct_detect)), 6),
            "mean_available_lead_s_when_detected": round(
                float(np.mean(time_true[pos][detected_any])) if np.any(detected_any) else 0.0, 6
            ),
            "correct_joint_on_positive_rate": round(float(np.mean(
                correct_detect & (pred_comp[pos] == true_comp[pos]) & (pred_i[pos] == true_i[pos])
            )), 6),
        })
    if np.any(neg):
        out.update({
            "false_alarm_rate_on_no_change": round(
                float(np.mean(pred_c[neg] != none_idx)), 6
            ),
            "mean_predicted_time_no_change_s": round(float(np.mean(time_pred[neg])), 6),
        })
    return out


def _rss_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, timeout=2
        ).strip()
        return float(out.split()[0]) / 1024.0
    except Exception:
        try:
            import resource
            rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            # macOS ru_maxrss is bytes; Linux is KB
            return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
        except Exception:
            return None


def _measure_onnx_latency(
    sess: Any, np_inputs: dict[str, np.ndarray], *, iters: int, warmup: int
) -> dict[str, float]:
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
        "iters": n, "threads": 1,
        "median_ms": round(times[n // 2], 4),
        "p95_ms": round(times[p95], 4),
        "mean_ms": round(sum(times) / n, 4),
    }


def measure_resources(
    sess: Any, np_inputs: dict[str, np.ndarray], *, duration_s: float
) -> dict[str, Any]:
    """连续 ONNX 推理测 RSS 与进程 CPU 占用（不执行任何桌面动作）。"""
    duration_s = max(0.3, float(duration_s))
    rss_samples: list[tuple[float, float]] = []
    start_rss = _rss_mb()
    if start_rss is not None:
        rss_samples.append((0.0, start_rss))
    cpu0 = time.process_time()
    wall0 = time.monotonic()
    next_sample = 0.15
    iterations = 0
    while True:
        sess.run(ONNX_OUTPUT_NAMES, np_inputs)
        iterations += 1
        elapsed = time.monotonic() - wall0
        if elapsed >= next_sample:
            cur = _rss_mb()
            if cur is not None:
                rss_samples.append((round(elapsed, 4), round(cur, 3)))
            next_sample += 0.15
        if elapsed >= duration_s:
            break
    wall = time.monotonic() - wall0
    cpu = time.process_time() - cpu0
    end_rss = _rss_mb()
    if end_rss is not None:
        rss_samples.append((round(wall, 4), round(end_rss, 3)))
    rss_vals = [v for _, v in rss_samples]
    slope: float | None = None
    slope_reliable = wall >= 10.0
    if slope_reliable and len(rss_samples) >= 2:
        ts = np.array([t for t, _ in rss_samples], dtype=np.float64)
        vs = np.array(rss_vals, dtype=np.float64)
        if float(np.ptp(ts)) > 0:
            slope = float(np.polyfit(ts, vs, 1)[0]) * 60.0  # MB/min
    return {
        "duration_s": round(wall, 3),
        "iterations": int(iterations),
        "throughput_inferences_per_s": round(iterations / max(wall, 1e-6), 1),
        "rss_start_mb": round(start_rss, 3) if start_rss is not None else None,
        "rss_end_mb": round(end_rss, 3) if end_rss is not None else None,
        "rss_peak_mb": round(max(rss_vals), 3) if rss_vals else None,
        "rss_min_mb": round(min(rss_vals), 3) if rss_vals else None,
        "rss_delta_mb": round((end_rss - start_rss), 3) if (start_rss is not None and end_rss is not None) else None,
        "rss_slope_mb_per_min": round(slope, 4) if slope is not None else None,
        "rss_slope_reliable": bool(slope_reliable),
        "rss_slope_note": "slope computed only when duration >= 10s; short tests may show OS page reclaim noise",
        "cpu_seconds": round(cpu, 3),
        "cpu_utilization_percent": round(100.0 * cpu / max(wall, 1e-6), 2),
        "rss_samples": rss_samples[:80],
    }


def _error_score(sample: dict[str, Any], item: dict[str, Any]) -> tuple[float, list[str]]:
    reasons: list[str] = []
    pred_c = int(np.argmax(item["change_prob"]))
    pred_comp = int(np.argmax(item["component_prob"]))
    pred_i = int(np.argmax(item["intent_prob"]))
    score = 0.0
    if pred_c != sample["change_idx"]:
        reasons.append("change_type_wrong")
        score += 1.0
    if pred_comp != sample["component_idx"]:
        reasons.append("component_wrong")
        score += 0.5
    if pred_i != sample["intent_idx"]:
        reasons.append("intent_wrong")
        score += 0.5
    state_mse = float(np.mean((item["state_pred"] - sample["state_target"]) ** 2))
    if state_mse > 0.05:
        reasons.append("state_mse_high")
    score += state_mse
    time_err = abs(float(item["time_pred"]) - float(sample["time_true"]))
    if time_err > 0.1:
        reasons.append("time_error_high")
    score += time_err
    return round(score, 6), reasons


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def run_benchmark(
    *,
    data_dirs: list[str | Path],
    out_dir: str | Path,
    checkpoint: str | Path | None = None,
    onnx_path: str | Path | None = None,
    model: StructuredFIMPredictor | None = None,
    include_synthetic: bool = False,
    latency_iters: int = 100,
    resource_seconds: float = DEFAULT_RESOURCE_SECONDS,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    max_error_samples: int = 50,
) -> dict[str, Any]:
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"out_dir is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    if model is None:
        if checkpoint is None:
            raise ValueError("either model or checkpoint is required")
        model, _ = load_checkpoint(checkpoint)
    model.eval()
    if onnx_path is None:
        raise ValueError("onnx_path is required")
    onnx_path = Path(onnx_path).resolve()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"missing ONNX model: {onnx_path}")

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    roots = [Path(d).resolve() for d in data_dirs]
    all_rows = _load_records(roots)
    rows = _select_real_records(all_rows, include_synthetic)
    if not rows:
        raise ValueError(
            "no evaluation samples after filtering; pass real_desktop processed data "
            "or --include-synthetic for pipeline smoke test"
        )
    samples = [_load_sample(r) for r in rows]
    pred = _predict_all(model, samples, sess, uncertainty_threshold=uncertainty_threshold)
    items = pred["items"]

    # overall / per label source / per app
    overall = _group_metrics(samples, items)
    label_source_groups: dict[str, Any] = {}
    for src in sorted({str(s["label_source"]) for s in samples}):
        idxs = [i for i, s in enumerate(samples) if str(s["label_source"]) == src]
        label_source_groups[src] = _group_metrics(
            [samples[i] for i in idxs], [items[i] for i in idxs]
        )
        label_source_groups[src]["n_samples"] = len(idxs)
    if "human" not in label_source_groups:
        label_source_groups["human"] = {
            "n_samples": 0,
            "status": "no human-labeled real samples available",
        }
    if "weak_label" not in label_source_groups:
        label_source_groups["weak_label"] = {"n_samples": 0, "status": "no weak_label samples"}

    app_groups: dict[str, Any] = {}
    for app in sorted({str(s["app"]) for s in samples}):
        idxs = [i for i, s in enumerate(samples) if str(s["app"]) == app]
        app_groups[app] = _group_metrics([samples[i] for i in idxs], [items[i] for i in idxs])
        app_groups[app]["n_samples"] = len(idxs)
        app_groups[app]["status"] = (
            "insufficient_samples" if len(idxs) < MIN_RELIABLE_SAMPLES else "ok"
        )

    change_pred = np.array([int(np.argmax(it["change_prob"])) for it in items])
    comp_pred = np.array([int(np.argmax(it["component_prob"])) for it in items])
    intent_pred = np.array([int(np.argmax(it["intent_prob"])) for it in items])
    change_true = np.array([s["change_idx"] for s in samples])
    comp_true = np.array([s["component_idx"] for s in samples])
    intent_true = np.array([s["intent_idx"] for s in samples])
    cms = {
        "change_type": {
            "labels": CHANGE_TYPES,
            "matrix": confusion_matrix(change_pred, change_true, NUM_CHANGE),
        },
        "component": {
            "labels": COMPONENTS,
            "matrix": confusion_matrix(comp_pred, comp_true, NUM_COMPONENT),
        },
        "intent": {
            "labels": INTENTS,
            "matrix": confusion_matrix(intent_pred, intent_true, NUM_INTENT),
        },
    }
    (out / "confusion_matrix.json").write_text(
        json.dumps(cms, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Persistence baseline: predict no UI change
    n = len(samples)
    baseline = _core_metrics(
        np.tile(np.array([0, 0, 0, 0, 0.5, 0.5, 0, 0], dtype=np.float32), (n, 1)),
        np.stack([s["state_target"] for s in samples], axis=0),
        np.zeros(n, dtype=int), change_true,
        np.full(n, COMPONENT_TO_IDX["unknown"], dtype=int), comp_true,
        np.zeros(n, dtype=int), intent_true,
        np.ones(n, dtype=np.float32), np.array([s["time_true"] for s in samples], dtype=np.float32),
    )

    # latency on first real sample (batch 1, CPU 1 thread)
    first = samples[0]
    h = torch.from_numpy(_norm_history(first["history"]).copy()).unsqueeze(0)
    dt_t = torch.tensor([first["dt"]], dtype=torch.float32)
    ui_t = torch.from_numpy(first["ui_state"].copy()).unsqueeze(0)
    np_inputs = {
        "history": h.numpy().astype(np.float32),
        "dt": np.array([first["dt"]], dtype=np.float32),
        "ui_state": first["ui_state"][None, :].astype(np.float32),
    }
    torch_lat = torch_latency_ms(model, h, dt_t, ui_t, iters=latency_iters, warmup=20, threads=1)
    onnx_lat = _measure_onnx_latency(sess, np_inputs, iters=latency_iters, warmup=20)
    resources = measure_resources(sess, np_inputs, duration_s=resource_seconds)

    lead = lead_time_metrics(samples, items)

    # error samples
    err_rows: list[dict[str, Any]] = []
    for s, it in zip(samples, items):
        score, reasons = _error_score(s, it)
        state_mse = float(np.mean((it["state_pred"] - s["state_target"]) ** 2))
        err_rows.append({
            "id": s["id"], "session_id": s["session_id"], "app": s["app"],
            "scenario": s["scenario"], "label_source": s["label_source"],
            "source": s["source"], "error_score": score, "reasons": reasons,
            "is_joint_error": any(r in ("change_type_wrong", "component_wrong", "intent_wrong") for r in reasons),
            "true": {"change_type": s["change_name"], "component": s["component_name"],
                     "intent": s["intent_name"], "time_to_change": s["time_true"]},
            "pred": {"change_type": CHANGE_TYPES[int(np.argmax(it["change_prob"]))],
                     "component": COMPONENTS[int(np.argmax(it["component_prob"]))],
                     "intent": INTENTS[int(np.argmax(it["intent_prob"]))],
                     "time_to_change": round(it["time_pred"], 6)},
            "state_mse": round(state_mse, 6),
            "confidence": round(it["confidence"], 6),
            "uncertainty_score": round(it["uncertainty_score"], 6),
            "uncertainty_flag": it["uncertainty_flag"],
            "frame": s["frame_path"], "future": s["future_path"],
        })
    err_rows.sort(key=lambda r: r["error_score"], reverse=True)
    error_samples = err_rows[: int(max_error_samples)]
    (out / "error_samples.json").write_text(
        json.dumps({
            "n_total": len(err_rows),
            "n_joint_errors": sum(1 for r in err_rows if r["is_joint_error"]),
            "n_flagged_error_samples": len(error_samples),
            "note": "real weak_label samples only unless include_synthetic was passed",
            "samples": error_samples,
        }, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    performance = {
        "inference_backend_for_benchmark": "onnxruntime CPUExecutionProvider (metrics use torch; parity checked against ONNX)",
        "latency": {
            "note": "batch=1, CPU 1 thread, input = first real sample",
            "torch_cpu": torch_lat,
            "onnx_cpu": onnx_lat,
            "onnx_bytes": onnx_path.stat().st_size,
            "torch_onnx_max_abs_diff_over_all_samples": pred["max_torch_onnx_abs_diff"],
        },
        "continuous_runtime": {
            "note": "ONNX Runtime inference-only loop; no input control (Shadow Mode)",
            **resources,
        },
        "lead_time": lead,
        "persistence_baseline": baseline,
    }
    (out / "performance.json").write_text(
        json.dumps(performance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    n_real = len(samples)
    weak_n = label_source_groups["weak_label"].get("n_samples", 0)
    human_n = label_source_groups["human"].get("n_samples", 0)
    warnings = [
        "真实评测样本仅来自 source=real_desktop；synthetic 数据不计入真实 benchmark。",
        "真实样本来源标注：human=%d，weak_label=%d；human 与 weak_label 分开统计。" % (human_n, weak_n),
    ]
    if n_real < MIN_RELIABLE_SAMPLES:
        warnings.append(
            f"n_real={n_real} < {MIN_RELIABLE_SAMPLES}：样本量不足，以下指标仅用于验证评测系统流程，"
            "不是可信的真实世界准确率结论。"
        )
    if human_n == 0:
        warnings.append("没有真实人工标签（label_source=human）样本；弱标签成绩不等同于人工标注成绩。")
    if not include_synthetic:
        warnings.append("训练模型为阶段五 synthetic-only 模型；本 benchmark 衡量其零样本迁移到真实桌面的表现。")

    benchmark = {
        "phase": 6,
        "status": "insufficient_real_samples" if n_real < MIN_RELIABLE_SAMPLES else "ok",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": {
            "arch": model.arch,
            "parameters": count_parameters(model),
            "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
            "onnx": str(onnx_path),
            "training_data_note": "stage-5 checkpoint trained on synthetic predictor_mix_en only",
        },
        "data": {
            "data_dirs": [str(r) for r in roots],
            "n_records_total_in_files": len(all_rows),
            "n_samples_evaluated": n_real,
            "n_real_desktop_samples": n_real,
            "n_sessions": len({s["session_id"] for s in samples}),
            "sessions": sorted({str(s["session_id"]) for s in samples}),
            "apps": sorted({s["app"] for s in samples}),
            "label_sources": sorted({str(s["label_source"]) for s in samples}),
            "sources": sorted({str(s["source"]) for s in samples}),
            "include_synthetic": bool(include_synthetic),
            "min_reliable_samples": MIN_RELIABLE_SAMPLES,
            "state_feature_names": list(STATE_FEATURE_NAMES),
            "warning": "independent real test sessions required; stage-5 model trained on synthetic only",
        },
        "overall": overall,
        "by_label_source": label_source_groups,
        "by_app": app_groups,
        "persistence_baseline": baseline,
        "lead_time": lead,
        "warnings": warnings,
        "artifacts": {
            "benchmark_json": str(out / "benchmark.json"),
            "benchmark_md": str(out / "benchmark.md"),
            "confusion_matrix_json": str(out / "confusion_matrix.json"),
            "error_samples_json": str(out / "error_samples.json"),
            "error_report_md": str(out / "error_report.md"),
            "performance_json": str(out / "performance.json"),
            "performance_report_md": str(out / "performance_report.md"),
        },
    }
    (out / "benchmark.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # benchmark.md
    status_line = (
        f"**状态：{benchmark['status']}** — 真实评测样本数 {n_real}（可信门槛 {MIN_RELIABLE_SAMPLES}）"
    )
    ov = overall
    base = baseline
    bmd = [
        "# FIM Predictor 1.0 · 阶段六真实桌面评测 benchmark",
        "",
        f"- 生成时间：{benchmark['created_at']}",
        f"- {status_line}",
        f"- 模型：`{model.arch}`，参数量 {count_parameters(model)}；训练数据为阶段五 **synthetic-only** checkpoint。",
        f"- 评测数据：真实桌面 `source=real_desktop` 样本 {n_real} 条，Session {len(benchmark['data']['sessions'])} 个，"
        f"应用：{', '.join(benchmark['data']['apps'])}；标签来源：{', '.join(benchmark['data']['label_sources'])}。",
        "",
        "> 重要：本文件所有指标来自 `source=real_desktop` 的真实桌面帧 + 其原始 `label_source` 标签；\n"
        "其中 `label_source=weak_label` 为自动弱标签，不是人工标签。若样本量不足，不得宣传为真实世界准确率。",
        "",
        "## 总体指标（真实桌面样本）",
        "",
        _markdown_table(
            ["指标", "Predictor 1.0", "Persistence Baseline", "差值(模型-基线)"],
            [
                ["样本数", n_real, n_real, "—"],
                ["状态 MSE", _fmt(ov.get("state_mse"), 6), _fmt(base.get("state_mse"), 6),
                 _fmt((ov.get("state_mse", 0) - base.get("state_mse", 0)), 6)],
                ["状态准确率(|err|≤0.15)", _fmt(ov.get("state_acc_tol_0.15")), _fmt(base.get("state_acc_tol_0.15")),
                 _fmt(ov.get("state_acc_tol_0.15", 0) - base.get("state_acc_tol_0.15", 0))],
                ["change_type Acc", _fmt(ov.get("change_type_acc")), _fmt(base.get("change_type_acc")),
                 _fmt(ov.get("change_type_acc", 0) - base.get("change_type_acc", 0))],
                ["change_type Macro-F1", _fmt(ov.get("change_type_macro_f1")), _fmt(base.get("change_type_macro_f1")),
                 _fmt(ov.get("change_type_macro_f1", 0) - base.get("change_type_macro_f1", 0))],
                ["component Acc / Macro-F1", f"{_fmt(ov.get('component_acc'))} / {_fmt(ov.get('component_macro_f1'))}",
                 f"{_fmt(base.get('component_acc'))} / {_fmt(base.get('component_macro_f1'))}", "—"],
                ["intent Acc / Macro-F1", f"{_fmt(ov.get('intent_acc'))} / {_fmt(ov.get('intent_macro_f1'))}",
                 f"{_fmt(base.get('intent_acc'))} / {_fmt(base.get('intent_macro_f1'))}", "—"],
                ["三事件 joint Acc", _fmt(ov.get("joint_acc")), _fmt(base.get("joint_acc")),
                 _fmt(ov.get("joint_acc", 0) - base.get("joint_acc", 0))],
                ["time MAE / RMSE", f"{_fmt(ov.get('time_mae'))} / {_fmt(ov.get('time_rmse'))}",
                 f"{_fmt(base.get('time_mae'))} / {_fmt(base.get('time_rmse'))}",
                 _fmt(ov.get("time_mae", 0) - base.get("time_mae", 0))],
                ["ECE change / joint", f"{_fmt(ov.get('ece_change_type'))} / {_fmt(ov.get('ece_joint_confidence'))}", "—", "—"],
                ["uncertainty flag rate", _fmt(ov.get("uncertainty_flag_rate")), "—", "—"],
            ],
        ),
        "",
        "## 按标签来源分开统计（人工 vs 弱标注）",
        "",
        _markdown_table(
            ["label_source", "样本数", "joint Acc", "change Macro-F1", "time MAE", "说明"],
            [
                ["human", human_n,
                 _fmt(label_source_groups["human"].get("joint_acc")),
                 _fmt(label_source_groups["human"].get("change_type_macro_f1")),
                 _fmt(label_source_groups["human"].get("time_mae")),
                 "无人工标签数据，待人工标注后补充" if human_n == 0 else "人工标签"],
                ["weak_label", weak_n,
                 _fmt(label_source_groups["weak_label"].get("joint_acc")),
                 _fmt(label_source_groups["weak_label"].get("change_type_macro_f1")),
                 _fmt(label_source_groups["weak_label"].get("time_mae")),
                 "自动差分弱标签，不是人工真值"],
            ],
        ),
        "",
        "## 按应用统计",
        "",
        _markdown_table(
            ["app", "样本数", "状态", "joint Acc", "change Macro-F1", "time MAE"],
            [[app, g.get("n_samples"), g.get("status"), _fmt(g.get("joint_acc")),
              _fmt(g.get("change_type_macro_f1")), _fmt(g.get("time_mae"))]
             for app, g in app_groups.items()],
        ),
        "",
        "## 各 change_type 误报率（one-vs-rest）",
        "",
        _markdown_table(
            ["class", "support", "predicted", "FP", "FPR=FP/(FP+TN)", "FDR=FP/(TP+FP)"],
            [[name, d["support"], d["predicted_count"], d["fp"], _fmt(d["false_positive_rate"]),
              _fmt(d["false_discovery_rate"])]
             for name, d in ov.get("false_positive_by_change_type", {}).items()],
        ),
        "",
        "## 预测提前量 / 延迟 / 资源 / 混淆矩阵",
        "",
        f"- 预测提前量：`{json.dumps(lead, ensure_ascii=False)}`",
        f"- 推理延迟：PyTorch CPU median {torch_lat['median_ms']} ms / P95 {torch_lat['p95_ms']} ms；"
        f"ONNX CPU median {onnx_lat['median_ms']} ms / P95 {onnx_lat['p95_ms']} ms；"
        f"PyTorch/ONNX 最大绝对差 {pred['max_torch_onnx_abs_diff']:.2e}",
        f"- 持续运行 {resources['duration_s']}s：{resources['iterations']} 次推理，"
        f"RSS {resources['rss_start_mb']} → {resources['rss_end_mb']} MB（峰值 {resources['rss_peak_mb']} MB，"
        f"斜率 {resources['rss_slope_mb_per_min'] if resources['rss_slope_mb_per_min'] is not None else '—（时长<10s不计算）'} MB/min），"
        f"进程 CPU {resources['cpu_utilization_percent']}%",
        "- 混淆矩阵文件：`confusion_matrix.json`（change_type 9×9、component 9×9、intent 8×8）",
        "- 错误样本：`error_samples.json` / `error_report.md`",
        "- 性能详情：`performance.json` / `performance_report.md`",
        "",
        "## 警告与边界",
        "",
    ]
    bmd.extend(f"- {w}" for w in warnings)
    bmd += [
        "",
        "## 数据来源与可复现命令",
        "",
        "```bash",
        f"cd {TRAINING_DIR}",
        ".venv/bin/python predictor/benchmark_v1.py \\",
        f"  --data-dirs {' '.join(str(r) for r in roots)} \\",
        f"  --checkpoint {benchmark['model']['checkpoint']} \\",
        f"  --onnx {onnx_path} --out-dir {out}",
        "```",
        "",
        "注意：测试标签与数据划分未修改；原始 `labels.jsonl` 的 `label_source=weak_label` 如实保留。",
    ]
    (out / "benchmark.md").write_text("\n".join(bmd), encoding="utf-8")

    # error_report.md
    erd = [
        "# FIM Predictor 1.0 · 阶段六错误样本报告",
        "",
        f"- 样本总数：{len(err_rows)}；joint 错误样本数：{sum(1 for r in err_rows if r['is_joint_error'])}",
        "- 错误样本按 `error_score = change_wrong*1 + component_wrong*0.5 + intent_wrong*0.5 + state_mse + |time_err|` 排序。",
        "",
    ]
    if error_samples:
        erd.append(_markdown_table(
            ["id", "app", "label_source", "true(change/comp/intent/t)", "pred(change/comp/intent/t)",
             "state_mse", "conf", "uncertainty", "reasons"],
            [[r["id"], r["app"], r["label_source"],
              f"{r['true']['change_type']}/{r['true']['component']}/{r['true']['intent']}/{r['true']['time_to_change']}",
              f"{r['pred']['change_type']}/{r['pred']['component']}/{r['pred']['intent']}/{r['pred']['time_to_change']}",
              _fmt(r["state_mse"], 4), _fmt(r["confidence"], 3), _fmt(r["uncertainty_score"], 3),
              ", ".join(r["reasons"]) or "none"]
             for r in error_samples]
        ))
    else:
        erd.append("无错误样本。")
    erd += [
        "",
        "说明：当前真实样本量不足时，错误样本表可能只有 1 条或为空，不能据此判断模型真实误报分布。"
        "若需要可视化检查，可用 `training/predictor/visualize_dataset.py` 对同一数据集生成拼图。",
    ]
    (out / "error_report.md").write_text("\n".join(erd), encoding="utf-8")

    # performance_report.md
    prd = [
        "# FIM Predictor 1.0 · 阶段六性能报告（真实样本输入）",
        "",
        f"- 输入：`{first['id']}`（真实桌面 sample，batch=1，CPU 1 线程）。",
        f"- 模型：`{model.arch}`，{count_parameters(model)} 参数；ONNX `{onnx_path.name}`（{onnx_path.stat().st_size} 字节）。",
        "",
        "## 推理延迟",
        "",
        _markdown_table(
            ["runtime", "median ms", "P95 ms", "mean ms", "iters"],
            [["PyTorch CPU", torch_lat["median_ms"], torch_lat["p95_ms"], torch_lat["mean_ms"], torch_lat["iters"]],
             ["ONNX Runtime CPU", onnx_lat["median_ms"], onnx_lat["p95_ms"], onnx_lat["mean_ms"], onnx_lat["iters"]]],
        ),
        "",
        f"PyTorch/ONNX 逐样本最大输出绝对差：`{pred['max_torch_onnx_abs_diff']:.2e}`。",
        "",
        "## 持续运行资源占用（ONNX，仅推理，不控制桌面）",
        "",
        _markdown_table(
            ["指标", "数值"],
            [
                ["duration_s", resources["duration_s"]],
                ["iterations", resources["iterations"]],
                ["throughput (inf/s)", resources["throughput_inferences_per_s"]],
                ["RSS start / end / peak (MB)", f"{resources['rss_start_mb']} / {resources['rss_end_mb']} / {resources['rss_peak_mb']}"],
                ["RSS delta (MB)", resources["rss_delta_mb"]],
                ["RSS slope (MB/min)", resources["rss_slope_mb_per_min"] if resources["rss_slope_mb_per_min"] is not None else "—（时长<10s不计算）"],
                ["process CPU utilization (%)", resources["cpu_utilization_percent"]],
            ],
        ),
        "",
        "说明：RSS 通过 `ps -o rss=` 采样，每个采样点间隔约 0.15s；短时测试只能作为冒烟，"
        "长时稳定性需延长 `--resource-seconds` 复测；macOS 可能回收空闲页导致 RSS 回落，"
        "判断内存泄漏应关注长时间峰值趋势而非单次起止值。",
        "",
        "## 预测提前量（真实样本）",
        "",
        _markdown_table(["字段", "数值"], [[k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v] for k, v in lead.items()]),
        "",
        "## Persistence 对比（同一个真实数据集）",
        "",
        _markdown_table(
            ["指标", "Predictor", "Persistence"],
            [
                ["state_mse", _fmt(ov.get("state_mse"), 6), _fmt(base.get("state_mse"), 6)],
                ["change_type_acc", _fmt(ov.get("change_type_acc")), _fmt(base.get("change_type_acc"))],
                ["change_type_macro_f1", _fmt(ov.get("change_type_macro_f1")), _fmt(base.get("change_type_macro_f1"))],
                ["joint_acc", _fmt(ov.get("joint_acc")), _fmt(base.get("joint_acc"))],
                ["time_mae", _fmt(ov.get("time_mae")), _fmt(base.get("time_mae"))],
            ],
        ),
    ]
    (out / "performance_report.md").write_text("\n".join(prd), encoding="utf-8")
    return benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 6 real desktop benchmark for FIM Predictor 1.0")
    p.add_argument("--data-dirs", nargs="+", default=[str(TRAINING_DIR / "data" / "predictor_real_phase3")])
    p.add_argument("--out-dir", default=str(TRAINING_DIR / "outputs" / "predictor" / "v1_phase6_real_eval"))
    p.add_argument("--checkpoint", default=str(TRAINING_DIR / "outputs" / "predictor" / "v1_phase5_en" / "fim_predictor_v1_best.pt"))
    p.add_argument("--onnx", default=str(TRAINING_DIR / "outputs" / "predictor" / "v1_phase5_en" / "fim_predictor_v1.onnx"))
    p.add_argument("--include-synthetic", action="store_true")
    p.add_argument("--latency-iters", type=int, default=100)
    p.add_argument("--resource-seconds", type=float, default=DEFAULT_RESOURCE_SECONDS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_benchmark(
        data_dirs=args.data_dirs, out_dir=args.out_dir, checkpoint=args.checkpoint,
        onnx_path=args.onnx, include_synthetic=args.include_synthetic,
        latency_iters=args.latency_iters, resource_seconds=args.resource_seconds,
    )
    print(json.dumps({
        "status": result["status"],
        "benchmark_json": result["artifacts"]["benchmark_json"],
        "benchmark_md": result["artifacts"]["benchmark_md"],
        "n_samples": result["data"]["n_samples_evaluated"],
        "label_sources": result["data"]["label_sources"],
        "overall_joint_acc": result["overall"].get("joint_acc"),
        "baseline_joint_acc": result["persistence_baseline"].get("joint_acc"),
        "overall_state_mse": result["overall"].get("state_mse"),
        "baseline_state_mse": result["persistence_baseline"].get("state_mse"),
        "warnings": result["warnings"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())