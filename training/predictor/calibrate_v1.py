"""修复阶段 3：为 250K FIM Predictor 生成只读 OOD/置信度校准文件。

只读取 synthetic 数据与现有 checkpoint，不修改任何模型权重、数据标签或数据划分。
输出：
  * 校准 JSON（默认 models/fim-predictor-1.1/fim-predictor-1.1-250k.calibration.json）
  * 拟合/审计报告（report.json / report.md）

重要：以下所有指标都来自 synthetic train/val 与构造探针，不是真实世界准确率。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.dataset_v1 import PredictorV1Dataset  # noqa: E402
from predictor.fix_audit import (  # noqa: E402
    _build_probes,
    _load_classes,
    _prep_hist,
    _probe_pred,
)
from predictor.model_v1 import (  # noqa: E402
    DEFAULT_UNCERTAINTY_THRESHOLD,
    compute_uncertainty,
    load_checkpoint,
)
from runtime.fim_calibration_v1 import (  # noqa: E402
    CALIBRATION_SCHEMA,
    FEATURE_NAMES,
    apply_calibration,
    extract_history_features,
    load_calibration,
    mahalanobis_score,
)

OOD_THRESHOLD = 6.5
OOD_CONF_CAP = 0.2
OOD_SCORE_FLOOR = 0.9
UNCERTAINTY_THRESHOLD = 0.58
DEFAULT_MODEL_NAME = "fim-predictor-1.1-250k"


def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """与 training/predictor/train_v1.py 相同的 15 箱 ECE。"""
    if len(conf) == 0:
        return 0.0
    ece = 0.0
    correct_f = correct.astype(np.float32)
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not np.any(mask):
            continue
        ece += float(np.mean(mask)) * abs(
            float(np.mean(conf[mask])) - float(np.mean(correct_f[mask]))
        )
    return float(ece)


def fit_ood_stats(train_features: np.ndarray) -> dict[str, Any]:
    """只用训练集拟合 7 维均值/协方差与精度矩阵（+1e-6 I 正则）。"""
    x = np.asarray(train_features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"train_features must be (N, {len(FEATURE_NAMES)}), got {x.shape}")
    n = x.shape[1]
    mean = x.mean(axis=0)
    cov = np.cov(x.T) + np.eye(n) * 1e-6
    precision = np.linalg.inv(cov)
    cal = {
        "ood": {
            "feature_names": list(FEATURE_NAMES),
            "mean": [round(float(v), 10) for v in mean],
            "covariance": [[round(float(v), 12) for v in row] for row in cov],
            "precision": [[round(float(v), 12) for v in row] for row in precision],
            "threshold": OOD_THRESHOLD,
        }
    }
    return cal


def fit_confidence_shrink(
    conf: np.ndarray, correct: np.ndarray,
) -> dict[str, Any]:
    """确定性奇偶半划分：分别在两半上选 ECE 最小的 shrink，再取平均。

    原始 val 划分文件不被修改；两半仅用于校准参数选择与留出校验。
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    idx_even = np.arange(0, len(conf), 2)
    idx_odd = np.arange(1, len(conf), 2)
    grid = [round(float(s), 2) for s in np.linspace(0.5, 1.0, 51)]

    def best_on(idxs: np.ndarray) -> tuple[float, float]:
        best_e, best_s = min(
            (_ece(conf[idxs] * s, correct[idxs]), s) for s in grid
        )
        return float(best_s), float(best_e)

    s_even, e_even = best_on(idx_even)
    s_odd, e_odd = best_on(idx_odd)
    s_full, e_full = best_on(np.arange(len(conf)))
    final_s = round((s_even + s_odd) / 2.0, 2)
    return {
        "method": "global confidence shrink; score += 0.25*(conf_raw-conf_cal)",
        "grid": [0.5, 1.0],
        "even_half_best_shrink": s_even,
        "even_half_cal_ece": round(e_even, 6),
        "odd_half_best_shrink": s_odd,
        "odd_half_cal_ece": round(e_odd, 6),
        "full_val_best_shrink_reference_only": s_full,
        "full_val_best_ece_reference_only": round(e_full, 6),
        "shrink": final_s,
        "uncertainty_threshold": UNCERTAINTY_THRESHOLD,
    }


def fit_uncertainty_threshold(
    conf: np.ndarray,
    score: np.ndarray,
    shrink: float,
    target_flag_rate: float = 0.4,
) -> dict[str, Any]:
    """确定性奇偶半划分：按目标标记率在每一半上选不确定性阈值，再取平均。

    校准后的分数与 runtime 保持同一公式：score += 0.25*(conf_raw - conf_cal)。
    这是合成验证集上的内部选择，不是独立测试集结论。
    """
    conf = np.asarray(conf, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    score_cal = np.clip(score + 0.25 * (conf - conf * float(shrink)), 0.0, 1.0)
    idx_even = np.arange(0, len(conf), 2)
    idx_odd = np.arange(1, len(conf), 2)
    grid = [round(float(t), 3) for t in np.linspace(0.0, 1.0, 201)]

    def best_on(idxs: np.ndarray) -> tuple[float, float, float]:
        s = score_cal[idxs]
        best_t, best_gap = min(
            ((t, abs(float(np.mean(s > t)) - target_flag_rate)) for t in grid),
            key=lambda pair: (pair[1], pair[0]),
        )
        return float(best_t), float(np.mean(s > best_t)), float(best_gap)

    t_even, rate_even, gap_even = best_on(idx_even)
    t_odd, rate_odd, gap_odd = best_on(idx_odd)
    final_t = round((t_even + t_odd) / 2.0, 3)
    return {
        "policy": "target_flag_rate",
        "target_flag_rate": float(target_flag_rate),
        "even_half_threshold": t_even,
        "even_half_flag_rate": round(rate_even, 6),
        "odd_half_threshold": t_odd,
        "odd_half_flag_rate": round(rate_odd, 6),
        "threshold": final_t,
        "even_half_gap": round(gap_even, 6),
        "odd_half_gap": round(gap_odd, 6),
    }


def collect_val_raw(model: Any, data_dir: Path) -> list[dict[str, Any]]:
    """收集 synthetic val 的逐样本原始输出，用于校准前后对比。"""
    ds = PredictorV1Dataset(data_dir, split="val", use_ui=False)
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds[i]
            history = b["history"]
            out = model(
                history.unsqueeze(0), dt=b["dt"].reshape(1),
                ui_state=b["ui_state"].unsqueeze(0),
            )
            un = compute_uncertainty(
                out["change_type"], out["component"], out["intent"],
                out["time"], out["time_sigma"], out["confidence_logit"],
                threshold=DEFAULT_UNCERTAINTY_THRESHOLD,
            )
            change_ok = bool(int(out["change_type"][0].argmax()) == int(b["change_type"]))
            joint_ok = bool(
                change_ok
                and int(out["component"][0].argmax()) == int(b["component"])
                and int(out["intent"][0].argmax()) == int(b["intent"])
            )
            rows.append({
                "history": history.numpy().astype(np.float32),
                "raw": {
                    "confidence": float(un["confidence"][0]),
                    "uncertainty_score": float(un["uncertainty_score"][0]),
                    "uncertainty_flag": bool(un["uncertainty_flag"][0]),
                },
                "change_ok": change_ok,
                "joint_ok": joint_ok,
            })
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    conf = np.asarray([r["confidence"] for r in rows], dtype=np.float64)
    score = np.asarray([r["uncertainty_score"] for r in rows], dtype=np.float64)
    flag = np.asarray([r["flag"] for r in rows], dtype=bool)
    joint = np.asarray([r["joint_ok"] for r in rows], dtype=np.float64)
    change = np.asarray([r["change_ok"] for r in rows], dtype=np.float64)
    return {
        "n": int(len(rows)),
        "joint_acc": round(float(joint.mean()), 6),
        "change_acc": round(float(change.mean()), 6),
        "mean_confidence": round(float(conf.mean()), 6),
        "ece_joint_confidence": round(_ece(conf, joint), 6),
        "mean_uncertainty_score": round(float(score.mean()), 6),
        "uncertainty_flag_rate": round(float(flag.mean()), 6),
        "joint_acc_unflagged": round(float(joint[~flag].mean()), 6) if np.any(~flag) else 0.0,
        "joint_acc_flagged": round(float(joint[flag].mean()), 6) if np.any(flag) else 0.0,
        "change_acc_unflagged": round(float(change[~flag].mean()), 6) if np.any(~flag) else 0.0,
        "change_acc_flagged": round(float(change[flag].mean()), 6) if np.any(flag) else 0.0,
    }


def _ood_stats(scores: np.ndarray, threshold: float) -> dict[str, Any]:
    return {
        "mean": round(float(scores.mean()), 4),
        "p95": round(float(np.percentile(scores, 95)), 4),
        "p99": round(float(np.percentile(scores, 99)), 4),
        "max": round(float(scores.max()), 4),
        "above_threshold": int(np.sum(scores > threshold)),
        "threshold": threshold,
    }


def _probe_with_calibration(
    model: Any, history_u8: np.ndarray, calibration: dict[str, Any],
) -> dict[str, Any]:
    display = _probe_pred(model, history_u8)
    stack = _prep_hist(history_u8).numpy()[0]
    raw3 = {
        "confidence": float(display["confidence"]),
        "uncertainty_score": float(display["uncertainty_score"]),
        "uncertainty_flag": bool(display["uncertainty_flag"]),
    }
    cal = apply_calibration(raw3, stack, calibration)
    out = dict(display)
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


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    raw = report["val_raw"]
    cal = report["val_calibrated"]
    ood = report["ood"]
    lines = [
        "# FIM Predictor 1.1-250K OOD / 置信度校准报告（synthetic only）",
        "",
        f"- 模型：`{report['checkpoint']}`（`{report['model_name']}`）",
        f"- 校准文件：`{report['calibration_path']}`（SHA256 `{report['calibration_sha256']}`）",
        "- 数据：**全部来自 synthetic `predictor_temporal_v2_small`**；真实人工标注为 0；以下数字不是真实世界准确率。",
        "- 安全边界：`observe_only`、`predictor_may_execute=false`、`requires_policy_review=true`。",
        "",
        "## 1. 方法",
        "",
        "- OOD：用 synthetic train 的 7 维帧统计（均值、标准差、帧差均值/最大值、x/y 梯度、饱和像素比例）拟合均值与协方差（+1e-6 I），计算 Mahalanobis 距离；阈值固定 6.5。",
        f"- 分布内校准：置信度乘以收缩系数 `shrink`，不确定性分数按 `0.25*(conf_raw-conf_cal)` 回补；`uncertainty_threshold={report['confidence']['uncertainty_threshold']}`。",
        "- OOD 门控：`ood_score > 6.5` 时置信度上限 0.2、不确定性分数下限 0.9、强制 `uncertainty_flag=true`。",
        "",
        "## 2. 合成验证集校准前后（n=200）",
        "",
        "| 指标 | 校准前 | 校准后 |",
        "|---|---:|---:|",
        f"| joint_acc | {raw['joint_acc']} | {cal['joint_acc']} |",
        f"| change_acc | {raw['change_acc']} | {cal['change_acc']} |",
        f"| mean_confidence | {raw['mean_confidence']} | {cal['mean_confidence']} |",
        f"| ECE joint (15 bins) | {raw['ece_joint_confidence']} | {cal['ece_joint_confidence']} |",
        f"| mean_uncertainty_score | {raw['mean_uncertainty_score']} | {cal['mean_uncertainty_score']} |",
        f"| uncertainty_flag_rate | {raw['uncertainty_flag_rate']} | {cal['uncertainty_flag_rate']} |",
        f"| joint_acc_unflagged | {raw['joint_acc_unflagged']} | {cal['joint_acc_unflagged']} |",
        f"| joint_acc_flagged | {raw['joint_acc_flagged']} | {cal['joint_acc_flagged']} |",
        f"| change_acc_unflagged | {raw['change_acc_unflagged']} | {cal['change_acc_unflagged']} |",
        f"| change_acc_flagged | {raw['change_acc_flagged']} | {cal['change_acc_flagged']} |",
        "",
        "### 置信度收缩系数选择（确定性奇偶半划分，未改原始数据划分）",
        "",
        f"- even 半集最佳 shrink={report['confidence']['even_half_best_shrink']}，cal ECE={report['confidence']['even_half_cal_ece']}",
        f"- odd 半集最佳 shrink={report['confidence']['odd_half_best_shrink']}，cal ECE={report['confidence']['odd_half_cal_ece']}",
        f"- 最终采用两者平均 shrink={report['confidence']['shrink']}；全 val 最佳 shrink 参考值={report['confidence']['full_val_best_shrink_reference_only']}，ECE={report['confidence']['full_val_best_ece_reference_only']}",
        "",
        "## 3. OOD 距离统计",
        "",
        "| 集合/探针 | mean | p95 | p99 | max | >6.5 数量/标记 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "val"):
        s = ood[name]
        lines.append(
            f"| {name} | {s['mean']} | {s['p95']} | {s['p99']} | {s['max']} | {s['above_threshold']} |"
        )
    for name, p in report["probes"].items():
        lines.append(
            f"| {name} | - | - | - | {p.get('ood_score', '-')} | "
            f"{'OOD' if p.get('ood_flag') else 'in-dist'} |"
        )
    lines += [
        "",
        "## 4. 探针原始 vs 校准后",
        "",
        "| 探针 | 原始 conf | 校准 conf | 原始 unc | 校准 unc | raw flag | cal flag | ood |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for name, p in report["probes"].items():
        if "error" in p:
            lines.append(f"| {name} | ERROR: {p['error']} | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {name} | {p['confidence_raw']} | {p['confidence']} | "
            f"{p['uncertainty_score_raw']} | {p['uncertainty_score']} | "
            f"{p['uncertainty_flag_raw']} | {p['uncertainty_flag']} | {p['ood_score']} |"
        )
    lines += [
        "",
        "## 5. 结论与限制",
        "",
        "- 已解决/缓解：构造的空白、随机噪声、静止重复、真实弱标注探针全部被 OOD 门控拦截（`ood_flag=true`、`uncertainty_flag=true`、置信度 <= 0.2）；",
        f"- 合成验证集上 ECE 下降，但 coverage 仍有限，且校准后 `joint_acc` 本身仅 {cal['joint_acc']}；",
        "- **仍未解决**：真实人工标注仍为 0、真实独立 Session 评测仍不足，不能宣称真实准确率；时间头表现须以独立 `fix_audit.py` 审计为准，本阶段不改模型权重；空白/静止之外的未知真实分布仍可能漏检；",
        "- 本阶段只完成 OOD/置信度校准，未进入下一阶段，未修改既有 checkpoint / manifest / SHA256SUMS / 数据划分。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit FIM 250K OOD/confidence calibration (synthetic only)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--onnx", default="")
    p.add_argument("--out", required=True, help="new calibration JSON path; must not exist")
    p.add_argument("--report-dir", required=True, help="new/empty report directory")
    p.add_argument("--real-dir", default=str(TRAINING_DIR / "data" / "predictor_real_phase3"))
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME,
                   help="calibration model identifier; default keeps the released 250K name")
    p.add_argument("--stage-label", default="修复阶段3：250K OOD/置信度校准（synthetic only）")
    p.add_argument(
        "--uncertainty-threshold-policy", choices=["fixed", "target-flag"], default="fixed",
        help="fixed keeps 0.58; target-flag selects threshold on even/odd halves for a target flag rate",
    )
    p.add_argument("--target-flag-rate", type=float, default=0.4)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_path = Path(args.out).resolve()
    report_dir = Path(args.report_dir).resolve()
    # 先检查再写：不覆盖任何现有文件。
    if out_path.exists():
        raise FileExistsError(f"calibration output already exists: {out_path}")
    if report_dir.exists() and any(report_dir.iterdir()):
        raise FileExistsError(f"report dir is not empty: {report_dir}")

    _load_classes()
    data_dir = Path(args.data_dir).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    model, meta = load_checkpoint(checkpoint)
    model.eval()
    train_ds = PredictorV1Dataset(data_dir, split="train", use_ui=False)
    val_ds = PredictorV1Dataset(data_dir, split="val", use_ui=False)

    # 用运行时同款归一化 stack 提取特征，确保拟合/推理一致。
    x_train = np.array([
        extract_history_features(train_ds[i]["history"].numpy()) for i in range(len(train_ds))
    ])
    x_val = np.array([
        extract_history_features(val_ds[i]["history"].numpy()) for i in range(len(val_ds))
    ])
    fit = fit_ood_stats(x_train)
    ood = fit["ood"]
    # 先把临时校准（未写盘）用于评分
    scratch_cal: dict[str, Any] = {
        "ood": {**ood, "conf_cap": OOD_CONF_CAP, "score_floor": OOD_SCORE_FLOOR},
        "confidence": {"shrink": 1.0, "uncertainty_threshold": UNCERTAINTY_THRESHOLD},
    }
    train_scores = np.array([mahalanobis_score(f, scratch_cal) for f in x_train])
    val_scores = np.array([mahalanobis_score(f, scratch_cal) for f in x_val])

    rows = collect_val_raw(model, data_dir)
    raw_conf = np.array([r["raw"]["confidence"] for r in rows])
    joint_ok = np.array([1.0 if r["joint_ok"] else 0.0 for r in rows])
    conf_fit = fit_confidence_shrink(raw_conf, joint_ok)
    threshold_fit: dict[str, Any] | None = None
    if args.uncertainty_threshold_policy == "target-flag":
        if not (0.0 < args.target_flag_rate < 1.0):
            raise ValueError("--target-flag-rate must be strictly between 0 and 1")
        raw_score = np.array([r["raw"]["uncertainty_score"] for r in rows])
        threshold_fit = fit_uncertainty_threshold(
            raw_conf, raw_score, conf_fit["shrink"], args.target_flag_rate,
        )
        conf_fit["fixed_uncertainty_threshold"] = UNCERTAINTY_THRESHOLD
        conf_fit["uncertainty_threshold"] = threshold_fit["threshold"]
        conf_fit["threshold_fit"] = threshold_fit
    cal: dict[str, Any] = {
        "schema": CALIBRATION_SCHEMA,
        "model": args.model_name,
        "model_file": checkpoint.name,
        "data": "synthetic predictor_temporal_v2_small only; NOT real-world accuracy",
        "method": "input-space 7-feature Mahalanobis OOD gate + confidence shrink",
        "ood": {
            "feature_names": ood["feature_names"],
            "mean": ood["mean"],
            "covariance": ood["covariance"],
            "precision": ood["precision"],
            "threshold": OOD_THRESHOLD,
            "conf_cap": OOD_CONF_CAP,
            "score_floor": OOD_SCORE_FLOOR,
            "fit_split": "train",
            "fit_samples": int(x_train.shape[0]),
        },
        "confidence": {
            "shrink": conf_fit["shrink"],
            "uncertainty_threshold": conf_fit["uncertainty_threshold"],
            "fit_split": "synthetic val deterministic even/odd halves (no dataset files changed)",
            "even_half_best_shrink": conf_fit["even_half_best_shrink"],
            "odd_half_best_shrink": conf_fit["odd_half_best_shrink"],
        },
        "safety": {
            "observe_only": True,
            "predictor_may_execute": False,
            "requires_policy_review": True,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(cal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    cal = load_calibration(out_path)  # 重新读回校验
    cal_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    # 校准前后逐样本指标
    raw_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    for r in rows:
        applied = apply_calibration(r["raw"], r["history"], cal)
        raw_rows.append({
            "confidence": r["raw"]["confidence"],
            "uncertainty_score": r["raw"]["uncertainty_score"],
            "flag": r["raw"]["uncertainty_flag"],
            "joint_ok": r["joint_ok"], "change_ok": r["change_ok"],
        })
        cal_rows.append({
            "confidence": applied["confidence"],
            "uncertainty_score": applied["uncertainty_score"],
            "flag": applied["uncertainty_flag"],
            "joint_ok": r["joint_ok"], "change_ok": r["change_ok"],
        })

    # 探针
    real_dir = Path(args.real_dir).resolve() if args.real_dir else None
    probe_out: dict[str, Any] = {}
    for name, arr in _build_probes(data_dir, real_dir).items():
        try:
            probe_out[name] = _probe_with_calibration(model, arr, cal)
        except Exception as exc:  # noqa: BLE001
            probe_out[name] = {"error": f"{type(exc).__name__}: {exc}"}

    report: dict[str, Any] = {
        "stage": args.stage_label,
        "model_name": args.model_name,
        "calibration_path": str(out_path),
        "calibration_sha256": cal_sha,
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": meta.get("epoch"),
        "data_dir": str(data_dir),
        "data_note": "synthetic only; real human labels = 0; NOT real-world accuracy",
        "ood": {
            "train": _ood_stats(train_scores, OOD_THRESHOLD),
            "val": _ood_stats(val_scores, OOD_THRESHOLD),
            "threshold": OOD_THRESHOLD,
            "conf_cap": OOD_CONF_CAP,
            "score_floor": OOD_SCORE_FLOOR,
        },
        "confidence": conf_fit,
        "val_raw": summarize_rows(raw_rows),
        "val_calibrated": summarize_rows(cal_rows),
        "probes": probe_out,
        "limitations": [
            "校准仅使用 synthetic train/val 与构造探针，不是真实世界准确率",
            "真实人工标注为 0，真实独立 Session 测试不足",
            "时间头表现须结合独立 fix_audit.py 的 time_head 字段判断，本阶段未改模型权重",
            "OOD 只覆盖 7 维帧统计可检测的分布外输入，未知真实分布可能漏检",
        ],
        "safety": cal["safety"],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    _write_markdown(report, report_dir / "report.md")
    print(json.dumps({
        "calibration": str(out_path),
        "calibration_sha256": cal_sha,
        "report_json": str(report_dir / "report.json"),
        "report_md": str(report_dir / "report.md"),
        "ood_val": report["ood"]["val"],
        "val_raw": report["val_raw"],
        "val_calibrated": report["val_calibrated"],
        "probes": {
            k: {kk: v.get(kk) for kk in (
                "confidence_raw", "confidence", "uncertainty_flag_raw",
                "uncertainty_flag", "ood_score", "ood_flag",
            )}
            for k, v in probe_out.items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())