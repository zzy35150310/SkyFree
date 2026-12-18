from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from infer import FIMStub
from realscreen import (
    RealscreenError,
    capture_frames,
    load_fim_or_stub,
    run_pipeline,
)


class FakeScreen:
    def __init__(self, frames):
        self._frames = list(frames)
        self._idx = 0
        self.closed = False

    def capture(self):
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def close(self):
        self.closed = True


def _changed_frames():
    f0 = Image.new("RGB", (160, 100), (240, 240, 240))
    f1 = f0.copy()
    draw = ImageDraw.Draw(f1)
    draw.rectangle([40, 30, 100, 70], fill=(20, 90, 220))
    return [f0, f1]


def test_pipeline_capture_save_diff_fim(tmp_path):
    backend = FakeScreen(_changed_frames())
    report = run_pipeline(
        backend=backend,
        interval_s=0,
        out_dir=tmp_path,
        fim=FIMStub(change_type="appear", component="button", intent="click", confidence=0.9),
    )
    assert report["ok"] is True
    assert report["backend"] == "FakeScreen"
    assert len(report["frames"]) == 2
    assert report["frames"][0]["width"] == 160 and report["frames"][0]["height"] == 100
    for frame in report["frames"]:
        path = Path(frame["path"])
        assert path.exists() and path.suffix == ".png"
    assert report["diff"]["changed"] is True
    assert report["diff"]["regions"]
    region = report["diff"]["regions"][0]
    assert region["x"] <= 40 and region["y"] <= 30
    assert report["fim"]["result"] == {
        "change_type": "appear",
        "component": "button",
        "intent": "click",
        "confidence": 0.9,
    }
    crop = report["fim"]["crop_box"]
    assert crop["w"] > 0 and crop["h"] > 0
    for key in ("capture_ms", "diff_ms", "fim_ms", "total_ms"):
        assert report["timings_ms"][key] >= 0


def test_pipeline_unchanged_frames_uses_stub_and_full_frame(tmp_path):
    f0 = Image.new("RGB", (64, 48), (230, 230, 230))
    backend = FakeScreen([f0, f0.copy()])
    report = run_pipeline(
        backend=backend,
        interval_s=0,
        out_dir=tmp_path,
        stub=True,
    )
    assert report["diff"]["changed"] is False
    assert report["diff"]["regions"] == []
    assert report["fim"]["crop_box"] == {"x": 0, "y": 0, "w": 64, "h": 48}
    assert report["fim"]["source"].startswith("stub")
    result = report["fim"]["result"]
    assert set(result) == {"change_type", "component", "intent", "confidence"}


def test_load_fim_or_stub_missing_checkpoint(tmp_path):
    predictor, source = load_fim_or_stub(tmp_path / "missing.pt")
    assert isinstance(predictor, FIMStub)
    assert "checkpoint not found" in source
    predictor2, source2 = load_fim_or_stub(stub=True)
    assert isinstance(predictor2, FIMStub)
    assert source2 == "stub (requested)"


def test_capture_frames_and_error_wrapping(tmp_path):
    class Broken:
        def capture(self):
            raise RuntimeError("boom")

        def close(self):
            pass

    with pytest.raises(RealscreenError) as ei:
        capture_frames(Broken(), frames=1)
    assert "boom" in str(ei.value)

    f0 = Image.new("RGB", (32, 24), (1, 2, 3))
    images, meta = capture_frames(FakeScreen([f0]), frames=1, interval_s=0, out_dir=tmp_path)
    assert len(images) == 1 and images[0].size == (32, 24)
    assert Path(meta[0]["path"]).exists()
