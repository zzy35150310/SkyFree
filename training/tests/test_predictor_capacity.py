"""容量阶梯测试：100K / 250K / 500K 参数量级模型必须可构建、可反向、可存取。"""
from __future__ import annotations

from pathlib import Path

import torch

from predictor.model_v1 import (
    ARCH_STRUCTURED_MOTION,
    MODEL_LINEUP,
    MOTION_CAPACITY_PRESETS,
    PREFERRED_TIER,
    PREFERRED_VARIANT,
    build_predictor,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from predictor.train_v1 import parse_args

TARGET_RANGES = {
    "motion_100k": (90_000, 115_000),
    "motion_250k": (230_000, 270_000),
    "motion_500k": (470_000, 530_000),
}


def test_capacity_presets_exist_and_alias_resolves():
    for name, cfg in MOTION_CAPACITY_PRESETS.items():
        assert name in TARGET_RANGES
        assert len(cfg["enc_channels"]) == 3
        assert cfg["fusion_dim"] > 0 and cfg["motion_dim"] > 0
    assert count_parameters(build_predictor("100k")) == count_parameters(
        build_predictor("motion_100k")
    )
    assert count_parameters(build_predictor("motion-250k")) == count_parameters(
        build_predictor("motion_250k")
    )
    assert count_parameters(build_predictor("500k")) == count_parameters(
        build_predictor("motion_500k")
    )


def test_model_lineup_uses_parameter_sizes_and_prefers_250k():
    assert PREFERRED_TIER == "250k"
    assert PREFERRED_VARIANT == "motion_250k"
    assert MODEL_LINEUP["250k"]["recommended"] is True
    assert sum(1 for v in MODEL_LINEUP.values() if v["recommended"]) == 1
    assert not any(key in MODEL_LINEUP for key in ("nano", "flash", "pro", "ultra"))
    aliases = {"58k": "motion", "100k": "motion_100k", "250k": "motion_250k", "500k": "motion_500k"}
    for tier, variant in aliases.items():
        assert MODEL_LINEUP[tier]["variant"] == variant
        assert count_parameters(build_predictor(tier)) == count_parameters(
            build_predictor(variant)
        )
        assert count_parameters(build_predictor(tier)) == MODEL_LINEUP[tier]["params"]


def test_capacity_ladder_parameter_targets_and_shapes():
    for variant, (lo, hi) in TARGET_RANGES.items():
        model = build_predictor(variant).eval()
        params = count_parameters(model)
        assert lo < params < hi, f"{variant} params={params}"
        assert model.arch == ARCH_STRUCTURED_MOTION
        assert model.time_head.in_features == model.fusion_dim + model.motion_dim
        assert model.time_log_sigma_head.in_features == model.fusion_dim + model.motion_dim
        with torch.no_grad():
            out = model(torch.zeros(2, 8, 64, 64))
        assert out["future_state"].shape == (2, 8)
        assert out["change_type"].shape == (2, 9)
        assert out["component"].shape == (2, 9)
        assert out["intent"].shape == (2, 8)
        for key in ("time", "time_sigma", "confidence_logit"):
            assert out[key].shape == (2,)
            assert torch.isfinite(out[key]).all()


def test_capacity_ladder_backward_and_checkpoint_roundtrip(tmp_path: Path):
    h = torch.randn(1, 8, 64, 64)
    for variant in TARGET_RANGES:
        model = build_predictor(variant)
        out = model(h)
        loss = (
            out["change_type"].mean()
            + out["component"].mean()
            + out["intent"].mean()
            + out["future_state"].mean()
            + out["time"].mean()
        )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)

        model.eval()
        path = save_checkpoint(tmp_path / f"{variant}.pt", model, {"phase": "capacity"})
        loaded, meta = load_checkpoint(path)
        assert meta["phase"] == "capacity"
        assert loaded.arch == ARCH_STRUCTURED_MOTION
        assert count_parameters(loaded) == count_parameters(model)
        with torch.no_grad():
            a, b = model(h), loaded(h)
        assert torch.allclose(a["time"], b["time"], atol=1e-6)
        assert torch.allclose(a["future_state"], b["future_state"], atol=1e-6)


def test_train_cli_accepts_capacity_variant():
    for variant in TARGET_RANGES:
        args = parse_args(["--variant", variant])
        assert args.variant == variant