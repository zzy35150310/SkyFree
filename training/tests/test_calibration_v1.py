"""修复阶段 3：250K OOD/置信度校准文件与拟合脚本测试（synthetic only）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from predictor import calibrate_v1
from predictor.fix_audit import _build_probes
from runtime.fim_calibration_v1 import (
    CALIBRATION_SCHEMA,
    FEATURE_NAMES,
    extract_history_features,
    load_calibration,
    mahalanobis_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CAL_PATH = REPO_ROOT / "models" / "fim-predictor-1.1" / "fim-predictor-1.1-250k.calibration.json"
DATA_DIR = REPO_ROOT / "training" / "data" / "predictor_temporal_v2_small"
REAL_DIR = REPO_ROOT / "training" / "data" / "predictor_real_phase3"


def test_calibration_file_schema_and_safety():
    assert CAL_PATH.is_file()
    cal = load_calibration(CAL_PATH)
    assert cal["schema"] == CALIBRATION_SCHEMA
    assert cal["model"] == "fim-predictor-1.1-250k"
    assert cal["ood"]["threshold"] == 6.5
    assert cal["ood"]["fit_split"] == "train"
    assert cal["ood"]["fit_samples"] == 800
    assert cal["ood"]["conf_cap"] == 0.2
    assert cal["ood"]["score_floor"] == 0.9
    assert cal["confidence"]["uncertainty_threshold"] == 0.58
    assert 0.5 <= cal["confidence"]["shrink"] <= 1.0
    assert cal["safety"] == {
        "observe_only": True,
        "predictor_may_execute": False,
        "requires_policy_review": True,
    }
    assert "synthetic" in cal["data"].lower()


def test_ood_threshold_separates_probes_when_synthetic_data_present():
    if not (DATA_DIR / "labels.jsonl").is_file():
        pytest.skip("synthetic dataset not present in this checkout")
    cal = load_calibration(CAL_PATH)
    probes = _build_probes(DATA_DIR, REAL_DIR if REAL_DIR.is_dir() else None)
    results = {}
    for name, arr in probes.items():
        norm = (arr.astype(np.float32) / 255.0 - 0.5) / 0.5
        results[name] = (mahalanobis_score(extract_history_features(norm), cal), norm)
    for name in ("blank_gray", "random_noise", "val_static_repeat"):
        assert results[name][0] > cal["ood"]["threshold"], name
    if "real_phase3_sample" in results:
        assert results["real_phase3_sample"][0] > cal["ood"]["threshold"]
    assert results["val_real_motion_sample"][0] < cal["ood"]["threshold"]


def test_val_split_has_zero_ood_flags_when_synthetic_data_present():
    if not (DATA_DIR / "labels.jsonl").is_file():
        pytest.skip("synthetic dataset not present in this checkout")
    cal = load_calibration(CAL_PATH)
    recs = [
        json.loads(line)
        for line in (DATA_DIR / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val = [r for r in recs if r["split"] == "val"]
    assert len(val) == 200
    scores = []
    for r in val:
        u8 = np.load(DATA_DIR / r["temporal"])
        norm = (u8.astype(np.float32) / 255.0 - 0.5) / 0.5
        scores.append(mahalanobis_score(extract_history_features(norm), cal))
    assert sum(s > cal["ood"]["threshold"] for s in scores) == 0


def test_calibrate_cli_refuses_to_overwrite_existing_calibration(tmp_path):
    # 既存校准文件不得被覆盖；检查发生在加载模型之前
    with pytest.raises(FileExistsError):
        calibrate_v1.main([
            "--data-dir", str(DATA_DIR),
            "--checkpoint", str(REPO_ROOT / "models/fim-predictor-1.1/fim-predictor-1.1-250k.pt"),
            "--out", str(CAL_PATH),
            "--report-dir", str(tmp_path / "report"),
        ])


def test_fit_ood_stats_shapes_and_precision_symmetry():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, len(FEATURE_NAMES)))
    fit = calibrate_v1.fit_ood_stats(x)
    mean = np.asarray(fit["ood"]["mean"])
    prec = np.asarray(fit["ood"]["precision"])
    assert mean.shape == (len(FEATURE_NAMES),)
    assert prec.shape == (len(FEATURE_NAMES), len(FEATURE_NAMES))
    assert np.allclose(prec, prec.T, atol=1e-6)

def test_calibrate_cli_supports_candidate_model_name_and_stage_label():
    """候选校准文件必须能写入独立模型名，避免冒充已发布的 250K。"""
    default_args = calibrate_v1.parse_args([
        "--data-dir", "d", "--checkpoint", "c", "--out", "o", "--report-dir", "r",
    ])
    assert default_args.model_name == "fim-predictor-1.1-250k"
    assert default_args.stage_label == "修复阶段3：250K OOD/置信度校准（synthetic only）"
    candidate_args = calibrate_v1.parse_args([
        "--data-dir", "d", "--checkpoint", "c", "--out", "o", "--report-dir", "r",
        "--model-name", "fim-predictor-1.1-250k-time-e50",
        "--stage-label", "修复阶段7：250K 长训候选重新校准与发布前审计",
    ])
    assert candidate_args.model_name == "fim-predictor-1.1-250k-time-e50"
    assert candidate_args.stage_label == "修复阶段7：250K 长训候选重新校准与发布前审计"
