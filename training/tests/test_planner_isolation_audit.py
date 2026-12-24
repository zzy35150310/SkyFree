"""P1-3 规划器隔离审计：真实 250K ONNX + 合成探针（只验隔离，不验准确率）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from predictor.planner_isolation_audit import (
    DEFAULT_FIM_V2,
    DEFAULT_V1_ONNX,
    run_audit,
)


def test_real_250k_planner_isolation_audit(tmp_path: Path):
    if not DEFAULT_FIM_V2.is_file():
        pytest.skip(f"local FIM v2 checkpoint missing: {DEFAULT_FIM_V2}")
    assert DEFAULT_V1_ONNX.is_file()
    out = tmp_path / "audit.json"
    report = run_audit(out, DEFAULT_FIM_V2, DEFAULT_V1_ONNX)
    assert out.is_file()
    assert report["data_note"].startswith("synthetic probe frames")
    assert report["all_checks_passed"] is True
    assert "预测1s后" not in report["adapter"]["summary"]
    assert "预测1s后" in report["legacy_injected_summary"]
    assert report["planner"]["lead_video_timeline"] == report["adapter"]["summary"]
    assert report["planner"]["subagent_video_summary"] == report["adapter"]["summary"]
    assert report["planner"]["lead_history_summary"] == "按需 FIM：画面无明显变化"
    safety = report["adapter"]["safety"]
    assert safety["shadow_mode"] is True
    assert safety["predictor_may_execute"] is False
    assert safety["requires_policy_review"] is True
    assert safety["bypass_allowed"] is False
    assert safety["predictor_authority"] == "observe_only"
    with pytest.raises(FileExistsError):
        run_audit(out, DEFAULT_FIM_V2, DEFAULT_V1_ONNX)