"""结构化未来 UI 状态目标（方案 B 的 8 维弱/视觉派生状态）。

从当前帧与未来帧（灰度）计算 8 维 [0,1] 状态向量，不依赖任何标签词表，
因此既适用于 synthetic 未来图，也适用于真实桌面 strong/weak 未来帧。
这些目标是确定性图像统计量，不是人工标注。
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

_TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from predictor.model_v1 import STATE_FEATURE_NAMES  # noqa: E402

TARGET_SIZE = 32
PIXEL_THRESHOLD = 0.06  # ≈15/255


def _to_gray_01(image: Image.Image | np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    if isinstance(image, Image.Image):
        gray = image.convert("L")
        if gray.size != (size, size):
            gray = gray.resize((size, size), Image.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            # RGB/RGBA -> 灰度
            rgb = arr[..., :3]
            arr = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        elif arr.ndim != 2:
            raise ValueError(f"expected 2D gray or 3D RGB image, got shape {arr.shape}")
        if arr.size and float(arr.max()) > 1.5:
            arr = arr / 255.0
        if arr.shape != (size, size):
            pil = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
            pil = pil.resize((size, size), Image.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def structured_state_target(
    current: Image.Image | np.ndarray,
    future: Image.Image | np.ndarray,
    size: int = TARGET_SIZE,
) -> np.ndarray:
    """返回 shape=(8,) float32，值域 [0,1]，顺序见 STATE_FEATURE_NAMES。"""
    cur = _to_gray_01(current, size)
    fut = _to_gray_01(future, size)
    diff = fut - cur
    absdiff = np.abs(diff)

    changed = absdiff > PIXEL_THRESHOLD
    changed_ratio = float(changed.mean())
    mean_abs_diff = float(absdiff.mean())
    bright_ratio = float((diff > PIXEL_THRESHOLD).mean())
    dark_ratio = float((diff < -PIXEL_THRESHOLD).mean())
    brightness_delta = float(np.clip((fut.mean() - cur.mean() + 1.0) / 2.0, 0.0, 1.0))
    contrast_delta = float(np.clip((fut.std() - cur.std() + 1.0) / 2.0, 0.0, 1.0))

    # 4×4 粗块布局变化：每块（8×8 像素）平均变化超过阈值算变化块
    block = size // 4
    coarse = changed.reshape(4, block, 4, block).mean(axis=(1, 3)) > 0.25
    layout_shift = float(coarse.mean())

    # 中心区域（中间一半）平均绝对差
    lo, hi = size // 4, size - size // 4
    center_change = float(absdiff[lo:hi, lo:hi].mean())

    out = np.array([
        changed_ratio, mean_abs_diff, bright_ratio, dark_ratio,
        brightness_delta, contrast_delta, layout_shift, center_change,
    ], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def target_info() -> dict[str, Any]:
    return {
        "dim": len(STATE_FEATURE_NAMES),
        "names": list(STATE_FEATURE_NAMES),
        "size": TARGET_SIZE,
        "pixel_threshold": PIXEL_THRESHOLD,
        "source": "deterministic image statistics from current/future frames; NOT human labels",
    }


__all__ = ["TARGET_SIZE", "PIXEL_THRESHOLD", "structured_state_target", "target_info"]