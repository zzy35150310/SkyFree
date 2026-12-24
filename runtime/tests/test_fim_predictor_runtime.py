"""FIM Predictor 1.0 运行时封装测试：历史 8 帧、懒加载失败降级、与按需 FIM 适配器集成。"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from runtime.fim_ondemand import OnDemandFIM, OnDemandVideoAdapter
from runtime.fim_predictor_runtime import FuturePredictor, format_future
from training.predictor.model import PredictorModel


def _img(color=(118, 120, 124), size=(400, 300), changed=False):
    img = Image.new("RGB", size, color)
    if changed:
        d = ImageDraw.Draw(img)
        d.rectangle((240, 110, 310, 150), fill=(240, 240, 250))
    return img


def _model():
    m = PredictorModel()
    m.eval()
    return m


def test_predictor_history_padding_and_decode():
    p = FuturePredictor(model=_model())
    assert p.model_loaded and p.observe_calls == 0
    r1 = p.observe(_img())
    assert r1 is not None and "error" not in r1
    assert r1["arch"] == "fim_predictor_1.0_smoke"
    assert r1["history_frames"] == 1 and r1["history_used"] == 8
    assert r1["change_type"] in {"none", "appear", "disappear", "text_change", "focus",
                                 "modal", "loading", "scroll", "selection"}
    assert 0.0 <= r1["confidence"] <= 1.0
    assert r1["time_to_change"] >= 0.0
    assert r1["state_shape"] == [32, 32]
    assert r1["model_loaded"] is True and r1["source"] == "injected"
    assert isinstance(r1["latency_ms"], float)

    last = r1
    for i in range(7):
        last = p.observe(_img(changed=(i % 2 == 1)))
    assert last["history_frames"] == 8
    assert p.observe_calls == 8 and p.infer_calls == 8
    assert "预测1s后" in format_future(last)
    p.close()
    assert p.observe(None) is None


def test_predictor_missing_checkpoint_is_graceful(tmp_path):
    p = FuturePredictor(checkpoint=tmp_path / "missing_predictor.pt")
    assert not p.model_loaded
    r = p.observe(_img())
    assert r is not None and r["model_loaded"] is False
    assert "error" in r and ("no such file" in r["error"].lower() or "not found" in r["error"].lower())
    assert "未来预测不可用" in format_future(r)
    assert FuturePredictor(model=_model(), enabled=False).observe(_img()) is None


def test_adapter_integrates_predictor_without_breaking_on_demand_fim():
    class FakeFIM:
        def __init__(self):
            self.calls = 0

        def predict(self, image, *, temporal=None, ax=None):
            self.calls += 1
            return {"change_type": "appear", "component": "button",
                    "intent": "click", "confidence": 0.91}

    frames = [_img(size=(320, 240)), _img(size=(320, 240), changed=True)]

    class Screen:
        def __init__(self):
            self.i = 0

        def capture(self, **kwargs):
            img = frames[min(self.i, len(frames) - 1)]
            self.i += 1
            self.last = img
            return img

    screen = Screen()
    fim = FakeFIM()
    predictor = FuturePredictor(model=_model())
    adapter = OnDemandVideoAdapter(
        OnDemandFIM(fim=fim), lambda: getattr(screen, "last", None), lambda: None,
        predictor=predictor,
    )
    screen.capture()
    adapter.digest()
    screen.capture()
    r = adapter.digest()
    assert fim.calls == 1
    assert r["future"] is not None and "error" not in r["future"]
    # P1-3：当前画面摘要保留 FIM v2 的 intent，未来预测只在独立字段/unified 中。
    assert "intent=click" in r["summary"] and "预测1s后" not in r["summary"]
    assert r["unified"]["future"]["available"] is True
    assert predictor.observe_calls == 2 and predictor.infer_calls == 2
    adapter.close()
    assert len(predictor._frames) == 0