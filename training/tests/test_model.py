import torch

from model import (
    FIMModel, NUM_CHANGE, NUM_COMPONENT, NUM_INTENT, count_parameters,
    load_checkpoint, save_checkpoint,
)
from synth import AX_DIM


def test_forward_shapes_and_param_budget():
    model = FIMModel().eval()
    n = count_parameters(model)
    assert n < 5_000_000
    assert n > 10_000
    frame = torch.randn(4, 3, 128, 128)
    temporal = torch.randn(4, 8, 64, 64)
    ax = torch.randn(4, AX_DIM)
    out = model(frame, temporal, ax)
    assert out["change_type"].shape == (4, NUM_CHANGE)
    assert out["component"].shape == (4, NUM_COMPONENT)
    assert out["intent"].shape == (4, NUM_INTENT)
    assert out["confidence_logit"].shape == (4, 1)


def test_predict_confidence_range():
    model = FIMModel().eval()
    preds = model.predict(torch.randn(3, 3, 128, 128), torch.randn(3, 8, 64, 64),
                          torch.randn(3, AX_DIM))
    assert preds["change_type"].shape == (3,)
    assert preds["component"].shape == (3,)
    assert preds["intent"].shape == (3,)
    assert preds["confidence"].shape == (3,)
    assert torch.all(preds["confidence"] >= 0) and torch.all(preds["confidence"] <= 1)


def test_checkpoint_roundtrip(tmp_path):
    model = FIMModel()
    save_checkpoint(tmp_path / "ckpt.pt", model, {"epoch": 1})
    loaded, meta = load_checkpoint(tmp_path / "ckpt.pt")
    assert meta == {"epoch": 1}
    x = (torch.randn(2, 3, 128, 128), torch.randn(2, 8, 64, 64), torch.randn(2, AX_DIM))
    model.eval()
    loaded.eval()
    a = model(*x)
    b = loaded(*x)
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5)
