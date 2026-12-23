"""Tests for FIM Predictor 1.0 prototype dataset/model/training helpers."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from predictor.future_dataset import FutureDataset
from predictor.model import (
    FUTURE_SIZE, PredictorModel, count_parameters, load_checkpoint, save_checkpoint,
)
from predictor.synth_future import generate_future_dataset
from predictor.train_predictor import _eval_with_targets, compute_loss, train_epoch


def _tiny_future(tmp_path):
    return generate_future_dataset(
        tmp_path / "future", n_train=24, n_val=8, seed=1234,
        real_bg_dir=None, real_ratio=0.0, overwrite=True,
    )


def test_future_dataset_schema_and_shapes(tmp_path):
    manifest = _tiny_future(tmp_path)
    assert manifest["dataset_type"] == "synthetic_future"
    assert manifest["source"] == "synthetic"
    assert manifest["label_source"] == "synthetic"
    assert manifest["n_train"] == 24 and manifest["n_val"] == 8
    ds = FutureDataset(tmp_path / "future", split="train")
    assert len(ds) == 24
    item = ds[0]
    assert item["temporal"].shape == (8, 64, 64)
    assert item["future_state"].shape == (1, FUTURE_SIZE, FUTURE_SIZE)
    assert item["dt"].shape == (1,)
    assert item["time"].ndim == 0
    assert 0.2 <= float(item["time"]) <= 1.0


def test_predictor_forward_and_params():
    model = PredictorModel().eval()
    n = count_parameters(model)
    assert 50_000 < n < 1_000_000
    temporal = torch.randn(4, 8, 64, 64)
    dt = torch.ones(4, 1)
    out = model(temporal, dt)
    assert out["future_state"].shape == (4, 1, FUTURE_SIZE, FUTURE_SIZE)
    assert out["change_type"].shape == (4, 9)
    assert out["component"].shape == (4, 9)
    assert out["intent"].shape == (4, 8)
    assert out["time"].shape == (4,)
    assert torch.all(out["time"] > 0)
    preds = model.predict(temporal, dt)
    assert preds["confidence"].shape == (4,)
    assert torch.all((preds["confidence"] >= 0) & (preds["confidence"] <= 1))


def test_one_training_step_and_eval_has_baseline(tmp_path):
    _tiny_future(tmp_path)
    ds = FutureDataset(tmp_path / "future", split="train")
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    model = PredictorModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = next(iter(loader))
    out = model(batch["temporal"], batch["dt"])
    loss, parts = compute_loss(out, batch)
    assert loss.requires_grad and "state_mse" in parts
    opt.zero_grad()
    loss.backward()
    opt.step()
    stats = train_epoch(model, loader, opt, torch.device("cpu"))
    assert "total" in stats
    metrics, baseline = _eval_with_targets(model, loader, torch.device("cpu"))
    for key in ("change_type_acc", "component_acc", "intent_acc", "joint_acc",
                "state_mse", "time_mae", "ece"):
        assert key in metrics
    for key in ("state_mse", "joint_acc", "change_type_acc"):
        assert key in baseline


def test_checkpoint_roundtrip(tmp_path):
    model = PredictorModel()
    save_checkpoint(tmp_path / "p.pt", model, {"epoch": 1})
    loaded, meta = load_checkpoint(tmp_path / "p.pt")
    assert meta == {"epoch": 1}
    x = torch.randn(2, 8, 64, 64)
    dt = torch.ones(2, 1)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        a = model(x, dt)
        b = loaded(x, dt)
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6)