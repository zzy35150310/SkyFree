"""FIM 1.1-250K OOD / 置信度校准测试（仅 synthetic 校准，安全边界不变）。"""
from __future__ import annotations

import copy

import numpy as np
import pytest
from PIL import Image

from runtime.fim_calibration_v1 import (
    CALIBRATION_SCHEMA,
    FEATURE_NAMES,
    apply_calibration,
    extract_history_features,
    load_calibration,
)
from runtime.fim_predictor_v1 import (
    DEFAULT_V1_CALIBRATION,
    V1PredictorRuntime,
)


def _blank_image():
    return Image.new("RGB", (320, 200), (128, 128, 128))


def test_default_calibration_blocks_blank_and_both_backends_match():
    assert DEFAULT_V1_CALIBRATION.is_file()
    cal = load_calibration(DEFAULT_V1_CALIBRATION)
    assert cal["schema"] == CALIBRATION_SCHEMA
    assert tuple(cal["ood"]["feature_names"]) == FEATURE_NAMES
    assert cal["safety"]["observe_only"] is True
    assert cal["safety"]["predictor_may_execute"] is False
    assert cal["safety"]["requires_policy_review"] is True

    results = {}
    for backend in ("onnx", "torch"):
        runtime = V1PredictorRuntime(backend=backend)
        assert runtime.summary()["calibration"]["loaded"] is True
        assert runtime.summary()["calibration"]["error"] is None
        last = None
        for i in range(8):
            last = runtime.observe(_blank_image(), ts=float(i))
        assert last is not None and "error" not in last
        assert last["calibration_applied"] is True
        assert last["ood_flag"] is True
        assert last["ood_score"] > 6.5
        assert last["confidence_raw"] > 0.8  # 未校准时是高置信误报
        assert last["confidence"] <= 0.2 + 1e-9
        assert last["uncertainty_flag"] is True
        assert last["uncertainty_score"] >= 0.9 - 1e-9
        assert last["uncertainty_threshold"] == 0.58
        # 安全边界不变
        assert last["shadow_mode"] is True
        assert last["authority"] == "observe_only"
        assert last["may_execute"] is False
        assert last["requires_policy_review"] is True
        assert last["arch"] == "fim_predictor_1.0_structured_gru_motion"
        results[backend] = last
        runtime.close()

    a, b = results["onnx"], results["torch"]
    assert abs(a["confidence"] - b["confidence"]) < 1e-6
    assert abs(a["uncertainty_score"] - b["uncertainty_score"]) < 1e-6
    assert abs(a["ood_score"] - b["ood_score"]) < 1e-4
    assert a["ood_flag"] == b["ood_flag"] is True


def test_missing_calibration_degrades_to_uncalibrated_without_blocking():
    # 默认 250K 模型 + 显式缺失的校准路径：只记录错误，不阻断推理
    runtime = V1PredictorRuntime(
        backend="onnx", calibration_path="/nonexistent/skyfree.calibration.json",
    )
    last = None
    for i in range(8):
        last = runtime.observe(_blank_image(), ts=float(i))
    assert last is not None and "error" not in last
    assert last["calibration_applied"] is False
    assert "ood_flag" not in last
    assert 0.0 <= last["confidence"] <= 1.0
    info = runtime.summary()["calibration"]
    assert info["loaded"] is False
    assert info["error"] and "FileNotFoundError" in info["error"]
    runtime.close()


def test_apply_calibration_in_distribution_branch_and_ood_cap():
    cal = load_calibration(DEFAULT_V1_CALIBRATION)
    history = np.zeros((8, 64, 64), dtype=np.float32)  # 归一化 0 = 中灰
    feats = extract_history_features(history)
    assert feats.shape == (7,)

    raw = {"confidence": 0.9, "uncertainty_score": 0.2, "uncertainty_flag": False}
    out = apply_calibration(raw, history, cal)
    assert out["ood_flag"] is True
    assert out["confidence"] <= 0.2 + 1e-9
    assert out["uncertainty_score"] >= 0.9 - 1e-9
    assert out["uncertainty_flag"] is True
    assert out["confidence_raw"] == 0.9
    assert "ood_flag" not in raw  # 不修改入参

    # 强制非 OOD 分支：只做收缩 + 阈值判断，验证公式
    relaxed = copy.deepcopy(cal)
    relaxed["ood"]["threshold"] = 1e9
    out2 = apply_calibration(raw, history, relaxed)
    shrink = float(cal["confidence"]["shrink"])
    assert out2["ood_flag"] is False
    assert abs(out2["confidence"] - 0.9 * shrink) < 1e-9
    expected_score = min(1.0, max(0.0, 0.2 + 0.25 * (0.9 - 0.9 * shrink)))
    assert abs(out2["uncertainty_score"] - expected_score) < 1e-9
    assert out2["uncertainty_flag"] is (expected_score > cal["confidence"]["uncertainty_threshold"])


def test_load_calibration_rejects_bad_schema(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "wrong"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration(bad)