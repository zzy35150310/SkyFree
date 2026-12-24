"""修复阶段 2 测试：显式运动特征与直接时间头（不依赖 ignored 训练产物）。"""
from __future__ import annotations

from pathlib import Path

import torch

from predictor.model_v1 import (
    ARCH_STRUCTURED,
    ARCH_STRUCTURED_MOTION,
    MOTION_FEATURE_DIM,
    StructuredFIMPredictor,
    build_predictor,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from predictor.onnx_v1 import export_onnx, verify_and_benchmark_onnx
from predictor.train_v1 import parse_args


def _dot_history(points: list[tuple[float, float]]) -> torch.Tensor:
    """在 64×64 灰底上画移动亮点，返回归一化到 [-1,1] 的 8 帧历史。"""
    if len(points) != 8:
        raise ValueError("need 8 points")
    h = torch.zeros(1, 8, 64, 64, dtype=torch.float32)
    yy, xx = torch.meshgrid(
        torch.arange(64, dtype=torch.float32),
        torch.arange(64, dtype=torch.float32),
        indexing="ij",
    )
    for t, (x, y) in enumerate(points):
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= 4.0
        h[0, t][mask] = 1.0
    return h * 2.0 - 1.0


def test_motion_model_shape_arch_and_parameter_budget():
    base = StructuredFIMPredictor()
    model = build_predictor("motion").eval()
    assert model.arch == ARCH_STRUCTURED_MOTION
    assert model.arch != ARCH_STRUCTURED
    assert 56_000 < count_parameters(base) < 60_000
    assert 58_000 < count_parameters(model) < 65_000
    out = model(torch.zeros(2, 8, 64, 64))
    assert out["future_state"].shape == (2, 8)
    assert out["change_type"].shape == (2, 9)
    assert out["component"].shape == (2, 9)
    assert out["intent"].shape == (2, 8)
    for key in ("time", "time_sigma", "confidence_logit"):
        assert out[key].shape == (2,)
        assert torch.isfinite(out[key]).all()
    # 时间头直接拼接 16 维运动嵌入（80 + 16），不再是纯 80 维融合向量。
    assert model.time_head.in_features == 96
    assert model.time_log_sigma_head.in_features == 96


def test_motion_features_static_and_moving_pointer():
    model = build_predictor("motion").eval()
    static = torch.full((1, 8, 64, 64), 0.25)
    sf = model._motion_features(static)
    assert sf.shape == (1, MOTION_FEATURE_DIM)
    assert torch.isfinite(sf).all()
    assert torch.allclose(sf, torch.zeros_like(sf), atol=1e-4)

    # 指针从左向右匀速靠近画面中心
    pts = [(8.0 + 2.0 * i, 32.0) for i in range(8)]
    mv = model._motion_features(_dot_history(pts))
    assert mv.shape == (1, MOTION_FEATURE_DIM)
    assert torch.isfinite(mv).all()
    # cx 序列位于特征 [0:7]；应逐渐增大，且速度为正。
    cx = mv[0, 0:7]
    assert torch.all(cx[1:] > cx[:-1])
    assert float(mv[0, 21:27].mean()) > 0.0  # dx
    # 当前估计位置与半径（特征 39、40、41）
    assert float(mv[0, 39]) > float(cx[-1])
    assert float(mv[0, 41]) > 0.0


def test_motion_checkpoint_roundtrip_and_old_checkpoint_load(tmp_path: Path):
    model = build_predictor("motion").eval()
    path = save_checkpoint(tmp_path / "motion.pt", model, {"phase": "fix2"})
    loaded, meta = load_checkpoint(path)
    assert loaded.arch == ARCH_STRUCTURED_MOTION
    assert meta["phase"] == "fix2"
    h = torch.randn(1, 8, 64, 64)
    with torch.no_grad():
        a, b = model(h), loaded(h)
    assert torch.allclose(a["time"], b["time"], atol=1e-6)
    assert torch.allclose(a["change_type"], b["change_type"], atol=1e-6)

    old = StructuredFIMPredictor().eval()
    old_path = save_checkpoint(tmp_path / "old.pt", old, {"phase": "old"})
    old_loaded, _ = load_checkpoint(old_path)
    assert old_loaded.arch == ARCH_STRUCTURED
    assert old_loaded.time_head.in_features == 80


def test_motion_onnx_export_and_parity(tmp_path: Path):
    model = build_predictor("motion").eval()
    onnx_path = export_onnx(model, tmp_path / "motion.onnx")
    info = verify_and_benchmark_onnx(model, onnx_path, iters=5, warmup=2)
    assert onnx_path.is_file() and onnx_path.stat().st_size > 100_000
    assert info["max_abs_diff_overall"] < 1e-4


def test_train_cli_accepts_motion_variant():
    args = parse_args(["--variant", "motion"])
    assert args.variant == "motion"
    args_default = parse_args([])
    assert args_default.variant == "structured"