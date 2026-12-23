"""Phase 4 测试：FIM Predictor 1.0 A/B 架构、可选输入、预测/不确定性、检查点与结构化状态目标。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from predictor.compare_phase4 import compare
from predictor.model_v1 import (
    ARCH_STRUCTURED,
    ARCH_VISUAL,
    FIMPredictorV1,
    STATE_FEATURE_NAMES,
    STRUCTURED_DIM,
    StructuredFIMPredictor,
    VisualFeatureFIMPredictor,
    build_predictor,
    compute_uncertainty,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from predictor.structured_state import structured_state_target, target_info


def _history(batch: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    return torch.randn(batch, 8, 64, 64, generator=g)


def test_forward_shapes_for_both_variants_and_optional_inputs():
    history = _history(2)
    dt = torch.tensor([0.6, 1.0])
    ui = torch.randn(2, 48)
    for cls, arch in ((StructuredFIMPredictor, ARCH_STRUCTURED), (VisualFeatureFIMPredictor, ARCH_VISUAL)):
        model = cls().eval()
        out = model(history, dt=dt, ui_state=ui)
        assert model.arch == arch
        assert out["change_type"].shape == (2, 9)
        assert out["component"].shape == (2, 9)
        assert out["intent"].shape == (2, 8)
        assert out["time"].shape == (2,) and torch.all(out["time"] >= 0)
        assert out["time_sigma"].shape == (2,)
        assert torch.all((out["time_sigma"] >= 0.02) & (out["time_sigma"] <= 5.0))
        assert out["confidence_logit"].shape == (2,)
        if cls is StructuredFIMPredictor:
            assert out["future_state"].shape == (2, STRUCTURED_DIM)
            assert torch.all((out["future_state"] >= 0) & (out["future_state"] <= 1))
        else:
            assert out["future_state"].shape == (2, 1, 16, 16)
            assert torch.all((out["future_state"] >= -1) & (out["future_state"] <= 1))
        # dt / ui 均可省略；单样本无 batch 维也可
        pred = model.predict(history[0])
        assert pred["change_type"].shape == (1,) and pred["change_type_probs"].shape == (1, 9)
        assert pred["future_state"].shape[0] == 1
        assert torch.all((pred["confidence"] >= 0) & (pred["confidence"] <= 1))
        assert torch.all((pred["uncertainty_score"] >= 0) & (pred["uncertainty_score"] <= 1))
        assert pred["uncertainty_flag"].dtype == torch.bool
        assert torch.equal(pred["change_type"], pred["change_type_probs"].argmax(dim=-1))
        # 可选输入确实会改变输出
        with torch.no_grad():
            a = model(history, dt=torch.tensor([0.2, 0.2]), ui_state=torch.zeros(2, 48))
            b = model(history, dt=torch.tensor([1.0, 1.0]), ui_state=torch.ones(2, 48))
        assert not torch.allclose(a["change_type"], b["change_type"])


def test_input_validation_and_variant_factory():
    model = build_predictor("structured")
    assert isinstance(model, StructuredFIMPredictor)
    assert isinstance(build_predictor("A"), VisualFeatureFIMPredictor)
    assert isinstance(FIMPredictorV1(), StructuredFIMPredictor)
    with pytest.raises(ValueError):
        build_predictor("nope")
    with pytest.raises(ValueError):
        model(torch.randn(4, 64, 64))  # 帧数不是 8
    with pytest.raises(ValueError):
        model(_history(2), dt=torch.tensor([1.0]))  # batch 不匹配
    with pytest.raises(ValueError):
        model(_history(2), ui_state=torch.zeros(2, 7))


def test_parameter_counts_are_small_and_measured():
    a = count_parameters(VisualFeatureFIMPredictor())
    b = count_parameters(StructuredFIMPredictor())
    assert 40_000 < b < 70_000
    assert 60_000 < a < 90_000
    assert a > b
    # 共享主干一致，差异只在 state_head：256*80+256 vs 8*80+8
    assert a - b == 20736 - 648


def test_uncertainty_marks_peaked_vs_uniform_predictions():
    b, c, i = 9, 9, 8
    peaked = compute_uncertainty(
        torch.tensor([[8.0] + [-8.0] * (b - 1)]),
        torch.tensor([[8.0] + [-8.0] * (c - 1)]),
        torch.tensor([[8.0] + [-8.0] * (i - 1)]),
        torch.tensor([0.4]), torch.tensor([0.05]), torch.tensor([4.0]),
    )
    uniform = compute_uncertainty(
        torch.zeros(1, b), torch.zeros(1, c), torch.zeros(1, i),
        torch.tensor([0.7]), torch.tensor([0.7]), torch.tensor([0.0]),
    )
    assert not bool(peaked["uncertainty_flag"]) and peaked["confidence"] > 0.9
    assert bool(uniform["uncertainty_flag"]) and uniform["confidence"] < 0.4
    assert uniform["event_entropy"] > 0.99
    assert peaked["uncertainty_score"] < uniform["uncertainty_score"]
    assert 0.0 <= float(peaked["uncertainty_score"]) <= 1.0


def test_checkpoint_roundtrip_and_no_overwrite(tmp_path):
    model = StructuredFIMPredictor().eval()
    meta = {"train_data_source": "none", "note": "phase4 shape-only checkpoint"}
    path = tmp_path / "predictor_v1.pt"
    save_checkpoint(path, model, meta)
    assert path.is_file()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, meta)
    loaded, loaded_meta = load_checkpoint(path)
    assert loaded.arch == ARCH_STRUCTURED and loaded_meta == meta
    h = _history(1)
    with torch.no_grad():
        o1 = model(h, dt=torch.tensor([1.0]), ui_state=torch.zeros(1, 48))
        o2 = loaded(h, dt=torch.tensor([1.0]), ui_state=torch.zeros(1, 48))
    for key in ("future_state", "change_type", "time", "time_sigma", "confidence_logit"):
        assert torch.allclose(o1[key], o2[key], atol=1e-6), key


def test_structured_state_target_semantics():
    assert target_info()["dim"] == 8 == len(STATE_FEATURE_NAMES)
    gray = Image.new("RGB", (128, 128), (100, 100, 100))
    same = structured_state_target(gray, gray)
    assert same.shape == (8,) and same.dtype == np.float32
    assert float(same[0]) == 0.0 and float(same[6]) == 0.0
    assert abs(float(same[4]) - 0.5) < 1e-4  # 亮度不变 -> 0.5
    assert abs(float(same[5]) - 0.5) < 1e-4  # 对比度不变 -> 0.5

    brighter = gray.copy()
    ImageDraw.Draw(brighter).rectangle((20, 20, 90, 90), fill=(250, 250, 250))
    t = structured_state_target(gray, brighter)
    assert float(t[0]) > 0.1 and float(t[2]) > 0.1  # changed_ratio / bright_ratio
    assert float(t[3]) == 0.0 and float(t[4]) > 0.5 and float(t[7]) > 0.1
    assert float(t[6]) > 0.0  # 粗块布局变化
    # numpy uint8 输入同样支持
    arr_a = np.full((64, 64), 80, np.uint8)
    arr_b = arr_a.copy()
    arr_b[10:30, 10:30] = 200
    t2 = structured_state_target(arr_a, arr_b)
    assert np.all((t2 >= 0) & (t2 <= 1)) and float(t2[2]) > float(t2[3])


def test_compare_script_reports_both_models(tmp_path):
    report = compare(iters=3, warmup=1)
    assert report["selected"] == "B_structured_state"
    assert set(report["variants"]) == {"A_visual_feature", "B_structured_state"}
    for v in report["variants"].values():
        assert v["parameters"] > 0 and v["cpu_latency"]["median_ms"] > 0
        assert v["cpu_latency"]["p95_ms"] >= 0
    assert report["delta_parameters_A_minus_B"] > 0
    assert len(report["structured_state_features"]) == 8
    out = tmp_path / "compare.json"
    # compare() 是纯函数；CLI 写盘在 main 中，这里只验证 JSON 可序列化
    out.write_text(json.dumps(report), encoding="utf-8")
    assert out.stat().st_size > 100