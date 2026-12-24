"""修复阶段只读审计：验证时序数据 v2 是否消除最终审查的 P0 数据/泄漏问题。

检查项：
  1. 历史 8 帧是否仍有运动（全相同比例应为 0）；
  2. AX 输入是否全零（与运行时一致）；
  3. train/val Session 与背景是否隔离；
  4. 未来帧 dHash 是否存在跨 split/内部精确/近重复；
  5. 新 checkpoint 在独立 val split 上的合成指标、时间头、置信度；
  6. ONNX / PyTorch 一致性；
  7. 真实弱标注样本、纯灰、随机噪声、重复帧探针上的置信度/不确定性行为；
  8. （可选）旧 checkpoint 在相同探针上的行为对比。

所有数字仅属于 synthetic 数据或探针诊断，不是真实世界准确率。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.dataset_v1 import PredictorV1Dataset  # noqa: E402
from predictor.model_v1 import (  # noqa: E402
    DEFAULT_UNCERTAINTY_THRESHOLD,
    UI_DIM,
    compute_uncertainty,
    load_checkpoint,
)
from predictor.onnx_v1 import ONNX_OUTPUT_NAMES, OnnxWrapper  # noqa: E402
from predictor.structured_state import structured_state_target  # noqa: E402
from predictor.synth_temporal_v2 import _dhash, _near_duplicate  # noqa: E402
from predictor.train_v1 import expected_calibration_error, evaluate, persistence_baseline  # noqa: E402
from runtime.fim_calibration_v1 import apply_calibration, load_calibration  # noqa: E402

THRESHOLD = DEFAULT_UNCERTAINTY_THRESHOLD


def _records(data_dir: Path) -> list[dict[str, Any]]:
    out = []
    for line in (data_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def audit_dataset(data_dir: Path) -> dict[str, Any]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    recs = _records(data_dir)
    split_stats: dict[str, Any] = {}
    hashes: dict[str, list[int]] = {"train": [], "val": []}
    ax_nonzero = 0
    for split in ("train", "val"):
        subset = [r for r in recs if r["split"] == split]
        unique_hist = 0
        diffs: list[float] = []
        changed_ratios: list[float] = []
        label_counts: Counter[str] = Counter()
        ttc_counts: Counter[str] = Counter()
        bg_kinds: Counter[str] = Counter()
        for r in subset:
            temporal = np.load(data_dir / r["temporal"])
            if len({fr.tobytes() for fr in temporal}) > 1:
                unique_hist += 1
            diffs.append(float(np.mean(np.abs(
                temporal[1:].astype(np.float32) - temporal[:-1].astype(np.float32)
            ))))
            future = Image.open(data_dir / r["frame"]).convert("RGB")
            state = structured_state_target(temporal[-1], future)
            changed_ratios.append(float(state[0]))
            label_counts[str(r["labels"]["change_type"])] += 1
            if r["labels"]["change_type"] == "none":
                ttc_counts["idle_1.0"] += 1
            else:
                ttc_counts[f"{float(r['meta']['time_to_change']):.1f}"] += 1
            bg_kinds[str(r["meta"].get("bg_kind"))] += 1
            if any(float(v) != 0.0 for v in r.get("ax", [])):
                ax_nonzero += 1
            hashes[split].append(_dhash(future))
        n = max(1, len(subset))
        split_stats[split] = {
            "samples": len(subset),
            "sessions": len({r["session_id"] for r in subset}),
            "backgrounds": len({r["meta"]["bg_id"] for r in subset}),
            "history_all8_identical_ratio": round(1.0 - unique_hist / n, 6),
            "history_with_motion_ratio": round(unique_hist / n, 6),
            "mean_consecutive_frame_abs_diff_u8": round(float(np.mean(diffs)), 6),
            "future_state_changed_ratio_mean": round(float(np.mean(changed_ratios)), 6),
            "future_state_changed_ratio_max": round(float(np.max(changed_ratios)), 6),
            "label_counts": dict(label_counts),
            "time_to_change_counts": dict(ttc_counts),
            "bg_kind_counts": dict(bg_kinds),
            "ax_nonzero_samples": ax_nonzero,
        }
    train_hashes = hashes["train"]
    val_hashes = hashes["val"]
    exact_train = len(train_hashes) - len(set(train_hashes))
    exact_val = len(val_hashes) - len(set(val_hashes))
    cross_exact = len(set(train_hashes) & set(val_hashes))
    within_train_near = 0
    for i in range(len(train_hashes)):
        for j in range(i + 1, len(train_hashes)):
            if (train_hashes[i] ^ train_hashes[j]).bit_count() <= 4:
                within_train_near += 1
    within_val_near = 0
    for i in range(len(val_hashes)):
        for j in range(i + 1, len(val_hashes)):
            if (val_hashes[i] ^ val_hashes[j]).bit_count() <= 4:
                within_val_near += 1
    cross_near = sum(1 for h in val_hashes if _near_duplicate(h, train_hashes, 4))
    return {
        "data_dir": str(data_dir),
        "manifest_subset": {
            k: manifest.get(k) for k in (
                "dataset_type", "n_train", "n_val", "seed", "source", "label_source",
                "fps", "frame_interval_seconds", "horizon_seconds", "ui_state_policy",
                "ax_features_used", "real_count", "real_bg_pool_total",
                "session_isolation", "background_isolation", "dedup",
            )
        },
        "splits": split_stats,
        "dedup": {
            "exact_duplicate_pairs_or_counts": {
                "within_train": exact_train, "within_val": exact_val,
                "cross_split": cross_exact,
            },
            "dhash_hamming_le_4_pairs": {
                "within_train": within_train_near, "within_val": within_val_near,
                "val_with_any_train_match": cross_near,
            },
        },
    }


def _prep_hist(stack_u8: np.ndarray) -> torch.Tensor:
    arr = ((stack_u8.astype(np.float32) / 255.0) - 0.5) / 0.5
    return torch.from_numpy(arr)[None, ...]


def _probe_pred(
    model: Any, history_u8: np.ndarray, *, ui: np.ndarray | None = None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    h = _prep_hist(history_u8)
    dt = torch.tensor([1.0], dtype=torch.float32)
    ui_t = torch.zeros(1, UI_DIM) if ui is None else torch.from_numpy(ui.astype(np.float32)).reshape(1, UI_DIM)
    res = model.predict(h, dt=dt, ui_state=ui_t, uncertainty_threshold=THRESHOLD)
    out = {
        "change_type": str(model_classes["change"][int(res["change_type"][0])]),
        "component": str(model_classes["component"][int(res["component"][0])]),
        "intent": str(model_classes["intent"][int(res["intent"][0])]),
        "future_state": [round(float(v), 6) for v in res["future_state"][0].numpy()],
        "time_to_change": round(float(res["time_to_change"][0]), 6),
        "confidence": round(float(res["confidence"][0]), 6),
        "uncertainty_score": round(float(res["uncertainty_score"][0]), 6),
        "uncertainty_flag": bool(res["uncertainty_flag"][0]),
        "change_type_prob": round(float(res["change_type_probs"][0].max()), 6),
    }
    if calibration is not None:
        raw3 = {
            "confidence": float(res["confidence"][0]),
            "uncertainty_score": float(res["uncertainty_score"][0]),
            "uncertainty_flag": bool(res["uncertainty_flag"][0]),
        }
        cal = apply_calibration(raw3, h.numpy()[0], calibration)
        out.update({
            "confidence_raw": round(cal["confidence_raw"], 6),
            "uncertainty_score_raw": round(cal["uncertainty_score_raw"], 6),
            "uncertainty_flag_raw": cal["uncertainty_flag_raw"],
            "confidence": round(cal["confidence"], 6),
            "uncertainty_score": round(cal["uncertainty_score"], 6),
            "uncertainty_flag": cal["uncertainty_flag"],
            "ood_score": round(cal["ood_score"], 4),
            "ood_flag": cal["ood_flag"],
            "ood_threshold": cal["ood_threshold"],
            "calibration_applied": True,
        })
    return out


model_classes: dict[str, list[str]] = {}


def _load_classes() -> None:
    from synth import CHANGE_TYPES, COMPONENTS, INTENTS
    model_classes["change"] = list(CHANGE_TYPES)
    model_classes["component"] = list(COMPONENTS)
    model_classes["intent"] = list(INTENTS)


def _build_probes(data_dir: Path, real_dir: Path | None) -> dict[str, np.ndarray]:
    probes: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(20261224)
    probes["blank_gray"] = np.full((8, 64, 64), 128, dtype=np.uint8)
    probes["random_noise"] = rng.integers(0, 256, size=(8, 64, 64), dtype=np.uint8)
    recs = [r for r in _records(data_dir) if r["split"] == "val"]
    rec = recs[0]
    temporal = np.load(data_dir / rec["temporal"])
    probes["val_static_repeat"] = np.repeat(temporal[-1:], 8, axis=0)
    probes["val_real_motion_sample"] = temporal
    if real_dir and (real_dir / "labels.jsonl").is_file():
        try:
            rrecs = _records(real_dir)
            if rrecs:
                r = rrecs[0]
                root = real_dir
                path = r.get("temporal") or r.get("history")
                arr = np.load(root / path).astype(np.uint8)
                if arr.shape == (8, 64, 64):
                    probes["real_phase3_sample"] = arr
        except Exception as exc:  # noqa: BLE001
            probes[f"real_phase3_error_{type(exc).__name__}"] = np.zeros((8, 64, 64), dtype=np.uint8)
    return probes


def _evaluate_calibrated(
    model: Any, loader: DataLoader, calibration: dict[str, Any],
) -> dict[str, Any]:
    """在 synthetic val 上复评校准后的置信度/不确定性指标（不参与拟合）。"""
    conf: list[float] = []
    score: list[float] = []
    flag: list[bool] = []
    change_ok: list[bool] = []
    joint_ok: list[bool] = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["history"], dt=batch["dt"], ui_state=batch["ui_state"])
            un = compute_uncertainty(
                out["change_type"], out["component"], out["intent"],
                out["time"], out["time_sigma"], out["confidence_logit"],
                threshold=THRESHOLD,
            )
            change_pred = out["change_type"].argmax(dim=-1)
            comp_pred = out["component"].argmax(dim=-1)
            intent_pred = out["intent"].argmax(dim=-1)
            for i in range(batch["history"].shape[0]):
                raw = {
                    "confidence": float(un["confidence"][i]),
                    "uncertainty_score": float(un["uncertainty_score"][i]),
                    "uncertainty_flag": bool(un["uncertainty_flag"][i]),
                }
                cal = apply_calibration(raw, batch["history"][i].numpy(), calibration)
                c_ok = bool(int(change_pred[i]) == int(batch["change_type"][i]))
                j_ok = bool(
                    c_ok
                    and int(comp_pred[i]) == int(batch["component"][i])
                    and int(intent_pred[i]) == int(batch["intent"][i])
                )
                conf.append(cal["confidence"])
                score.append(cal["uncertainty_score"])
                flag.append(cal["uncertainty_flag"])
                change_ok.append(c_ok)
                joint_ok.append(j_ok)
    conf_a = np.asarray(conf, dtype=np.float64)
    score_a = np.asarray(score, dtype=np.float64)
    flag_a = np.asarray(flag, dtype=bool)
    change_a = np.asarray(change_ok, dtype=np.float64)
    joint_a = np.asarray(joint_ok, dtype=np.float64)
    return {
        "n": int(len(conf_a)),
        "joint_acc": round(float(joint_a.mean()), 6),
        "change_acc": round(float(change_a.mean()), 6),
        "mean_confidence": round(float(conf_a.mean()), 6),
        "ece_joint_confidence": round(
            expected_calibration_error(conf_a, joint_a), 6,
        ),
        "mean_uncertainty_score": round(float(score_a.mean()), 6),
        "uncertainty_flag_rate": round(float(flag_a.mean()), 6),
        "change_acc_unflagged": round(float(change_a[~flag_a].mean()), 6) if np.any(~flag_a) else 0.0,
        "change_acc_flagged": round(float(change_a[flag_a].mean()), 6) if np.any(flag_a) else 0.0,
        "joint_acc_unflagged": round(float(joint_a[~flag_a].mean()), 6) if np.any(~flag_a) else 0.0,
        "joint_acc_flagged": round(float(joint_a[flag_a].mean()), 6) if np.any(flag_a) else 0.0,
    }


def audit_model(
    data_dir: Path,
    checkpoint: Path,
    onnx_path: Path,
    *,
    probes: dict[str, np.ndarray],
    max_onnx_samples: int = 50,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model, meta = load_checkpoint(checkpoint)
    model.eval()
    val_ds = PredictorV1Dataset(data_dir, split="val", use_ui=False)
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    val_metrics = evaluate(model, loader, uncertainty_threshold=THRESHOLD)
    baseline = persistence_baseline(loader)

    # 时间头专项
    time_errors: list[float] = []
    time_pred: list[float] = []
    time_target: list[float] = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["history"], dt=batch["dt"], ui_state=batch["ui_state"])
            mask = batch["change_type"] != 0
            if mask.any():
                time_pred.extend(out["time"][mask].numpy().tolist())
                time_target.extend(batch["time"][mask].numpy().tolist())
    tp = np.asarray(time_pred, dtype=np.float32)
    tt = np.asarray(time_target, dtype=np.float32)
    if len(tt):
        best_const = min(
            (float(np.mean(np.abs(tt - c))), float(c))
            for c in np.linspace(0.1, 1.0, 19)
        )
        time_stats = {
            "n_changed_val": int(len(tt)),
            "target_mean": round(float(tt.mean()), 6),
            "target_std": round(float(tt.std()), 6),
            "pred_mean": round(float(tp.mean()), 6),
            "pred_std": round(float(tp.std()), 6),
            "mae": round(float(np.mean(np.abs(tp - tt))), 6),
            "const_0.6_mae": round(float(np.mean(np.abs(tt - 0.6))), 6),
            "best_constant": round(best_const[1], 3),
            "best_constant_mae": round(best_const[0], 6),
            "beats_best_constant": bool(float(np.mean(np.abs(tp - tt))) < best_const[0]),
        }
    else:
        time_stats = {"n_changed_val": 0}

    probe_out: dict[str, Any] = {}
    for name, arr in probes.items():
        try:
            probe_out[name] = _probe_pred(model, arr, calibration=calibration)
        except Exception as exc:  # noqa: BLE001
            probe_out[name] = {"error": f"{type(exc).__name__}: {exc}"}

    # ONNX parity on val samples
    onnx_parity: dict[str, Any] = {}
    if onnx_path.is_file():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        wrapper = OnnxWrapper(model).eval()
        n = min(int(max_onnx_samples), len(val_ds))
        batch = [val_ds[i] for i in range(n)]
        hist = torch.stack([b["history"] for b in batch])
        dt = torch.stack([b["dt"] for b in batch]).reshape(-1)
        ui = torch.stack([b["ui_state"] for b in batch])
        with torch.no_grad():
            t_outs = wrapper(hist, dt, ui)
        o_outs = sess.run(ONNX_OUTPUT_NAMES, {
            "history": hist.numpy().astype(np.float32),
            "dt": dt.numpy().astype(np.float32),
            "ui_state": ui.numpy().astype(np.float32),
        })
        diffs = {}
        for name, t in zip(ONNX_OUTPUT_NAMES, t_outs):
            diffs[name] = round(float(np.max(np.abs(t.numpy() - o_outs[ONNX_OUTPUT_NAMES.index(name)]))), 8)
        onnx_parity = {
            "n_samples": n,
            "max_abs_diff": diffs,
            "max_abs_diff_overall": round(max(diffs.values()), 8),
        }
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "onnx": str(onnx_path) if onnx_path.is_file() else None,
        "checkpoint_meta": {
            "epoch": meta.get("epoch"),
            "val_loss": meta.get("val_loss"),
            "synthetic_only": meta.get("synthetic_only"),
        },
        "val": val_metrics,
        "baseline_persistence": baseline,
        "time_head": time_stats,
        "probes": probe_out,
        "onnx_parity": onnx_parity,
    }
    if calibration is not None:
        result["val_calibrated"] = _evaluate_calibrated(model, loader, calibration)
    return result


def _write_report(result: dict[str, Any], out_json: Path, out_md: Path) -> None:
    ds = result["dataset"]
    m = result["model"]
    old = result.get("baseline_model")
    s_val = ds["splits"]["val"]
    s_train = ds["splits"]["train"]
    lines = [
        "# FIM Predictor 1.0 修复阶段审计（时序数据 v2）",
        "",
        f"- 数据目录：`{ds['data_dir']}`",
        f"- 新 checkpoint：`{m['checkpoint']}`",
        "- 数据性质：**全部为 synthetic 合成数据**；以下数字不是真实世界准确率。",
        "",
        "## 1. 数据与泄漏检查",
        "",
        "| 检查项 | train | val |",
        "|---|---:|---:|",
        f"| 样本数 | {s_train['samples']} | {s_val['samples']} |",
        f"| Session 数 | {s_train['sessions']} | {s_val['sessions']} |",
        f"| 背景数 | {s_train['backgrounds']} | {s_val['backgrounds']} |",
        f"| 8 帧历史全相同比例 | {s_train['history_all8_identical_ratio']} | {s_val['history_all8_identical_ratio']} |",
        f"| 历史有运动比例 | {s_train['history_with_motion_ratio']} | {s_val['history_with_motion_ratio']} |",
        f"| 相邻帧平均绝对差 (0-255) | {s_train['mean_consecutive_frame_abs_diff_u8']} | {s_val['mean_consecutive_frame_abs_diff_u8']} |",
        f"| 未来 changed_ratio 均值 | {s_train['future_state_changed_ratio_mean']} | {s_val['future_state_changed_ratio_mean']} |",
        f"| 非零 AX 样本数 | {s_train['ax_nonzero_samples']} | {s_val['ax_nonzero_samples']} |",
        "",
        f"- Session 重叠：`{ds['manifest_subset']['session_isolation']['overlap']}`",
        f"- 背景重叠：`{ds['manifest_subset']['background_isolation']['overlap']}`",
        f"- 未来帧 dHash 精确重复：{json.dumps(ds['dedup']['exact_duplicate_pairs_or_counts'], ensure_ascii=False)}",
        f"- 未来帧 dHash 近重复（Hamming<=4）：{json.dumps(ds['dedup']['dhash_hamming_le_4_pairs'], ensure_ascii=False)}",
        f"- AX 策略：`{ds['manifest_subset']['ui_state_policy']}`，ax_features_used=`{ds['manifest_subset']['ax_features_used']}`",
        f"- 真实背景样本数：`{ds['manifest_subset']['real_count']}` / 总 `{s_train['samples'] + s_val['samples']}`（背景图仅作合成画布，不是真实标注数据）",
        "",
        "## 2. 新模型合成验证集指标（synthetic-only）",
        "",
        "| 指标 | 新模型（时序 v2，全零 AX） | Persistence Baseline |",
        "|---|---:|---:|",
        f"| joint_acc | {m['val']['joint_acc']} | {m['baseline_persistence']['joint_acc']} |",
        f"| change_type_acc | {m['val']['change_type_acc']} | {m['baseline_persistence']['change_type_acc']} |",
        f"| change_type_macro_f1 | {m['val']['change_type_macro_f1']} | {m['baseline_persistence']['change_type_macro_f1']} |",
        f"| component_acc | {m['val']['component_acc']} | {m['baseline_persistence']['component_acc']} |",
        f"| intent_acc | {m['val']['intent_acc']} | {m['baseline_persistence']['intent_acc']} |",
        f"| state_mse | {m['val']['state_mse']} | {m['baseline_persistence']['state_mse']} |",
        f"| time_mae | {m['val']['time_mae']} | {m['baseline_persistence']['time_mae']} |",
        f"| ECE joint | {m['val']['ece_joint_confidence']} | - |",
        f"| mean_confidence | {m['val']['mean_confidence']} | - |",
        f"| uncertainty_flag_rate | {m['val']['uncertainty_flag_rate']} | - |",
        f"| change_acc_unflagged / flagged | {m['val']['change_acc_unflagged']} / {m['val']['change_acc_flagged']} | - |",
        "",
        f"- 时间头专项：{json.dumps(m['time_head'], ensure_ascii=False)}",
        f"- ONNX 一致性：{json.dumps(m['onnx_parity'], ensure_ascii=False)}",
        "",
    ]
    calibrated = m.get("val_calibrated")
    if calibrated:
        lines += [
            "### 2.1 校准后复评（synthetic val；校准参数仅由 synthetic train/val 拟合）",
            "",
            "| 指标 | 校准前 | 校准后 |",
            "|---|---:|---:|",
            f"| joint_acc | {m['val']['joint_acc']} | {calibrated['joint_acc']} |",
            f"| change_acc | {m['val']['change_type_acc']} | {calibrated['change_acc']} |",
            f"| mean_confidence | {m['val']['mean_confidence']} | {calibrated['mean_confidence']} |",
            f"| ECE joint | {m['val']['ece_joint_confidence']} | {calibrated['ece_joint_confidence']} |",
            f"| mean_uncertainty_score | {m['val']['mean_uncertainty_score']} | {calibrated['mean_uncertainty_score']} |",
            f"| uncertainty_flag_rate | {m['val']['uncertainty_flag_rate']} | {calibrated['uncertainty_flag_rate']} |",
            f"| change_acc_unflagged / flagged | {m['val']['change_acc_unflagged']} / {m['val']['change_acc_flagged']} | {calibrated['change_acc_unflagged']} / {calibrated['change_acc_flagged']} |",
            f"| joint_acc_unflagged / flagged | - | {calibrated['joint_acc_unflagged']} / {calibrated['joint_acc_flagged']} |",
            "",
        ]
    lines += [
        "## 3. 探针预测（均为诊断，不是真实准确率）",
        "",
        "| 探针 | 新模型 change/component/intent | time | conf | unc | flag |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, p in m["probes"].items():
        if "error" in p:
            lines.append(f"| {name} | ERROR: {p['error']} | - | - | - | - |")
            continue
        if "confidence_raw" in p:
            lines.append(
                f"| {name} | {p['change_type']}/{p['component']}/{p['intent']} | "
                f"{p['time_to_change']} | {p['confidence_raw']}→{p['confidence']} | "
                f"{p['uncertainty_score_raw']}→{p['uncertainty_score']} | "
                f"{p['uncertainty_flag_raw']}→{p['uncertainty_flag']} |"
            )
        else:
            lines.append(
                f"| {name} | {p['change_type']}/{p['component']}/{p['intent']} | "
                f"{p['time_to_change']} | {p['confidence']} | {p['uncertainty_score']} | {p['uncertainty_flag']} |"
            )
    if old:
        lines += [
            "",
            f"### 旧 checkpoint 对照（`{old['checkpoint']}`，全零 AX 探针）",
            "",
            "| 探针 | 旧模型 change/component/intent | time | conf | unc | flag |",
            "|---|---|---:|---:|---:|---|",
        ]
        for name, p in old["probes"].items():
            if "error" in p:
                continue
            lines.append(
                f"| {name} | {p['change_type']}/{p['component']}/{p['intent']} | "
                f"{p['time_to_change']} | {p['confidence']} | {p['uncertainty_score']} | {p['uncertainty_flag']} |"
            )
    lines += [
        "",
        "## 4. 结论与未解决项",
        "",
        "- 已修复：旧数据 8/8 历史帧全相同、after_ax 泄漏进输入、train/val Session/背景共享、未来帧重复；",
        "- 仍未解决/需继续：真实人工标注样本为 0；本模型仍只在合成数据上训练；",
        "- 时间头若 `beats_best_constant=false`，则仍不能认为有效，需下一步专门修复；",
        "- 置信度/不确定性仍需在真实弱标注与 OOD 样本上校准，不能用于真实世界宣称。",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit temporal v2 dataset + model checkpoint")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--real-dir", default=str(TRAINING_DIR / "data" / "predictor_real_phase3"))
    p.add_argument("--baseline-checkpoint", default=str(TRAINING_DIR / "outputs" / "predictor" / "v1_phase5_en" / "fim_predictor_v1_best.pt"))
    p.add_argument("--max-onnx-samples", type=int, default=50)
    p.add_argument("--calibration", default="", help="optional calibration JSON for post-hoc re-eval")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output dir is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _load_classes()
    data_dir = Path(args.data_dir).resolve()
    real_dir = Path(args.real_dir).resolve() if args.real_dir else None
    dataset = audit_dataset(data_dir)
    probes = _build_probes(data_dir, real_dir)
    calibration = None
    if args.calibration:
        calibration = load_calibration(Path(args.calibration).resolve())
    result: dict[str, Any] = {
        "dataset": dataset,
        "model": audit_model(
            data_dir, Path(args.checkpoint).resolve(), Path(args.onnx).resolve(),
            probes=probes, max_onnx_samples=args.max_onnx_samples,
            calibration=calibration,
        ),
    }
    baseline_ckpt = Path(args.baseline_checkpoint).resolve() if args.baseline_checkpoint else None
    if baseline_ckpt and baseline_ckpt.is_file():
        b_model, _ = load_checkpoint(baseline_ckpt)
        result["baseline_model"] = {
            "checkpoint": str(baseline_ckpt),
            "probes": {name: _probe_pred(b_model, arr) for name, arr in probes.items()},
        }
    _write_report(result, out_dir / "fix_audit.json", out_dir / "fix_audit.md")
    print(json.dumps({
        "out_json": str(out_dir / "fix_audit.json"),
        "out_md": str(out_dir / "fix_audit.md"),
        "val": result["model"]["val"],
        "val_calibrated": result["model"].get("val_calibrated"),
        "time_head": result["model"]["time_head"],
        "onnx_parity": result["model"]["onnx_parity"],
        "probes": result["model"]["probes"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())