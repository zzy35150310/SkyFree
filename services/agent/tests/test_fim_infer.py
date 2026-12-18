from pathlib import Path

import pytest
from PIL import Image

from training.infer import (
    CHANGE_TYPES,
    COMPONENTS,
    FIMError,
    FIMInferencer,
    FIMStub,
    INTENTS,
    load_fim,
)


def test_fim_stub_shape_and_fixed_rule(tmp_path):
    img = Image.new("RGB", (64, 64), (240, 240, 240))
    p = tmp_path / "frame.png"
    img.save(p)
    stub = FIMStub()
    out = stub.predict(p)
    assert set(out) == {"change_type", "component", "intent", "confidence"}
    assert out["change_type"] in CHANGE_TYPES
    assert out["component"] in COMPONENTS
    assert out["intent"] in INTENTS
    assert 0.0 <= out["confidence"] <= 1.0
    fixed = FIMStub(change_type="modal", component="dialog", intent="confirm", confidence=0.9)
    assert fixed.predict(img) == {
        "change_type": "modal",
        "component": "dialog",
        "intent": "confirm",
        "confidence": 0.9,
    }
    dark = stub.predict(Image.new("RGB", (64, 64), (0, 0, 0)))
    assert dark["intent"] == "idle"


def test_fim_missing_checkpoint_clear_error(tmp_path):
    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError) as ei:
        load_fim(missing)
    msg = str(ei.value)
    assert "not found" in msg and "FIMStub" in msg
    with pytest.raises(FileNotFoundError):
        FIMInferencer(missing)
    with pytest.raises(FileNotFoundError):
        FIMStub().predict(tmp_path / "missing.png")


def test_fim_onnx_without_runtime_has_clear_error(tmp_path):
    onnx_path = tmp_path / "fim.onnx"
    onnx_path.write_bytes(b"not-a-real-onnx")
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        with pytest.raises(FIMError) as ei:
            FIMInferencer(onnx_path)
        assert "onnxruntime" in str(ei.value)
    else:  # pragma: no cover
        with pytest.raises(FIMError):
            FIMInferencer(onnx_path)
