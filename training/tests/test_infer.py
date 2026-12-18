from pathlib import Path

import pytest
from PIL import Image

from infer import FIMError, FIMInferencer, FIMStub, load_fim
from model import FIMModel, save_checkpoint
from synth import CHANGE_TYPES, COMPONENTS, INTENTS


def test_fim_checkpoint_inference(tmp_path):
    ckpt = tmp_path / "fim.pt"
    save_checkpoint(ckpt, FIMModel(), {"epoch": 0})
    infer = load_fim(ckpt)
    img = Image.new("RGB", (200, 150), (120, 80, 200))
    out = infer.predict(img)
    assert set(out) == {"change_type", "component", "intent", "confidence"}
    assert out["change_type"] in CHANGE_TYPES
    assert out["component"] in COMPONENTS
    assert out["intent"] in INTENTS
    assert 0.0 <= out["confidence"] <= 1.0
    out2 = infer.predict(img)
    assert out == out2


def test_fim_inferencer_missing_and_onnx_clear(tmp_path):
    with pytest.raises(FileNotFoundError) as ei:
        FIMInferencer(tmp_path / "nope.pt")
    assert "not found" in str(ei.value)
    onnx = tmp_path / "fim.onnx"
    onnx.write_bytes(b"x")
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        with pytest.raises(FIMError) as ei2:
            FIMInferencer(onnx)
        assert "onnxruntime" in str(ei2.value)
    else:  # pragma: no cover
        with pytest.raises(FIMError):
            FIMInferencer(onnx)


def test_fim_stub_available_without_torch():
    stub = FIMStub()
    out = stub.predict(Image.new("RGB", (32, 32), (250, 250, 250)))
    assert out["intent"] in INTENTS
    assert isinstance(out["confidence"], float)
