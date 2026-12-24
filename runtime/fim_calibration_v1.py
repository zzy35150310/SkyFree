"""FIM Predictor 1.1 运行时校准：7 维输入统计 OOD 门控 + 置信度收缩。

设计目标（只做影子参考，不授予执行权限）：
  * 用训练集（synthetic train）的 7 维帧统计拟合均值/协方差，对输入历史做
    Mahalanobis 距离检测；空白、静止、随机噪声和明显偏离训练分布的屏幕
    会被标记为 OOD，强制压低头置信并提高不确定性；
  * 对分布内样本按合成验证集选出的系数做保守的置信度收缩，避免高置信误报。

重要说明：
  * 校准参数只在 **synthetic** 数据上拟合与验证，不是真实世界准确率；
  * 本模块是纯 numpy 后处理，PyTorch / ONNX 两个后端共用；
  * 不修改模型权重，不覆盖任何既有 checkpoint。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_SCHEMA = "skyfree.fim.calibration.v1"
FEATURE_NAMES = (
    "mean",
    "std",
    "mean_abs_frame_diff",
    "max_abs_frame_diff",
    "mean_abs_dx",
    "mean_abs_dy",
    "saturated_frac",
)


def extract_history_features(history: np.ndarray) -> np.ndarray:
    """从归一化到 [-1, 1] 的灰度历史帧 (T, H, W) 提取 7 维稳健统计。"""
    arr = np.asarray(history, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"history must be (T, H, W), got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("history needs at least 2 frames")
    if not np.isfinite(arr).all():
        raise ValueError("history contains NaN or Inf")
    # 运行时帧范围 [-1, 1]；映射回 [0, 1] 与数据探索保持一致。
    u = np.clip((arr + 1.0) / 2.0, 0.0, 1.0)
    dif = np.abs(np.diff(u, axis=0))
    dx = np.abs(np.diff(u, axis=2))
    dy = np.abs(np.diff(u, axis=1))
    feats = np.array(
        [
            float(u.mean()),
            float(u.std()),
            float(dif.mean()),
            float(dif.max()),
            float(dx.mean()),
            float(dy.mean()),
            float(((u < 0.02) | (u > 0.98)).mean()),
        ],
        dtype=np.float64,
    )
    return feats


def load_calibration(path: str | Path) -> dict[str, Any]:
    """读取并校验校准 JSON；格式不合法时抛出 ValueError。"""
    p = Path(path)
    cal = json.loads(p.read_text(encoding="utf-8"))
    if cal.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(
            f"unexpected calibration schema {cal.get('schema')!r}, "
            f"expected {CALIBRATION_SCHEMA!r}"
        )
    ood = cal.get("ood") or {}
    names = tuple(ood.get("feature_names") or ())
    if names != FEATURE_NAMES:
        raise ValueError(f"unexpected calibration feature names: {names!r}")
    mean = np.asarray(ood.get("mean"), dtype=np.float64).reshape(-1)
    precision = np.asarray(ood.get("precision"), dtype=np.float64)
    n = len(FEATURE_NAMES)
    if mean.shape != (n,) or precision.shape != (n, n):
        raise ValueError(
            f"bad OOD matrix shapes: mean={mean.shape}, precision={precision.shape}"
        )
    if not (np.isfinite(mean).all() and np.isfinite(precision).all()):
        raise ValueError("calibration mean/precision contains NaN or Inf")
    threshold = float(ood.get("threshold"))
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"bad OOD threshold: {threshold!r}")
    conf = cal.get("confidence") or {}
    shrink = float(conf.get("shrink", 1.0))
    unc_thr = float(conf.get("uncertainty_threshold", 0.55))
    if not (0.0 < shrink <= 1.0):
        raise ValueError(f"bad confidence shrink: {shrink!r}")
    if not (0.0 < unc_thr < 1.0):
        raise ValueError(f"bad uncertainty threshold: {unc_thr!r}")
    return cal


def mahalanobis_score(features: np.ndarray, calibration: dict[str, Any]) -> float:
    """计算单个 7 维特征向量的 Mahalanobis 距离。"""
    ood = calibration["ood"]
    mean = np.asarray(ood["mean"], dtype=np.float64)
    precision = np.asarray(ood["precision"], dtype=np.float64)
    diff = np.asarray(features, dtype=np.float64) - mean
    sq = float(diff @ precision @ diff)
    return float(math.sqrt(max(0.0, sq)))


def apply_calibration(
    raw: dict[str, Any],
    history: np.ndarray,
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """把校准应用到单条原始预测（raw 至少含 confidence/uncertainty_score/uncertainty_flag）。

    返回新字典，不修改传入的 raw。附加字段：
      confidence_raw / uncertainty_score_raw / uncertainty_flag_raw
      ood_score / ood_flag / calibration_applied
      uncertainty_threshold_effective
    """
    ood = calibration["ood"]
    conf = calibration["confidence"]
    shrink = float(conf["shrink"])
    unc_thr = float(conf["uncertainty_threshold"])
    ood_thr = float(ood["threshold"])
    conf_cap = float(ood.get("conf_cap", 0.2))
    score_floor = float(ood.get("score_floor", 0.9))

    feats = extract_history_features(history)
    ood_score = mahalanobis_score(feats, calibration)
    ood_flag = bool(ood_score > ood_thr)

    conf_raw = float(raw["confidence"])
    score_raw = float(raw["uncertainty_score"])
    flag_raw = bool(raw["uncertainty_flag"])

    conf_cal = float(np.clip(conf_raw * shrink, 0.0, 1.0))
    # compute_uncertainty 中 confidence 的权重是 0.25；conf 下降时补回该差额。
    score_cal = float(np.clip(
        score_raw + 0.25 * (conf_raw - conf_cal), 0.0, 1.0,
    ))
    if ood_flag:
        conf_cal = min(conf_cal, conf_cap)
        score_cal = max(score_cal, score_floor)
        flag_cal = True
    else:
        flag_cal = bool(score_cal > unc_thr)

    out = dict(raw)
    out.update({
        "confidence": conf_cal,
        "uncertainty_score": score_cal,
        "uncertainty_flag": flag_cal,
        "confidence_raw": conf_raw,
        "uncertainty_score_raw": score_raw,
        "uncertainty_flag_raw": flag_raw,
        "ood_score": ood_score,
        "ood_flag": ood_flag,
        "ood_threshold": ood_thr,
        "uncertainty_threshold_effective": unc_thr,
        "calibration_applied": True,
    })
    return out