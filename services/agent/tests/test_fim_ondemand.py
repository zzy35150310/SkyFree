"""按需 FIM 测试：不常驻/不开线程、只在有变化时跑一次、只分析变化小片、懒加载、与 RealObserver 集成。"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from runtime.fim_ondemand import (
    AXSnapshotHook,
    OnDemandFIM,
    OnDemandVideoAdapter,
    ScreenCaptureHook,
    ax_features_from_snapshot,
    describe_region,
)
from services.agent.real_loop import RealObserver


class FakeFIM:
    def __init__(self, pred=None):
        self.calls = 0
        self.last = None
        self.pred = pred or {
            "change_type": "appear", "component": "button", "intent": "click", "confidence": 0.91,
        }

    def predict(self, image, *, temporal=None, ax=None):
        self.calls += 1
        self.last = {"image": image, "temporal": temporal, "ax": ax}
        return dict(self.pred)


def _base_img(w=400, h=300):
    return Image.new("RGB", (w, h), (118, 120, 124))


def _changed_img(w=400, h=300):
    img = _base_img(w, h)
    d = ImageDraw.Draw(img)
    d.rectangle((240, 110, 310, 150), fill=(240, 240, 250))
    return img


def test_no_inference_without_change_and_lazy_load():
    fim = FakeFIM()
    eng = OnDemandFIM(fim=fim)
    assert eng.analyze_calls == 0 and eng.infer_calls == 0
    img = _base_img()
    # 第一帧：只建基准，不跑模型
    r0 = eng.analyze(img)
    assert r0["changed"] is False and r0["skipped"] is True
    assert fim.calls == 0 and eng.infer_calls == 0
    # 画面没变：跳过，不跑模型
    r1 = eng.analyze(img)
    assert r1["changed"] is False
    assert fim.calls == 0 and eng.skipped_no_change >= 2
    # 有变化：只跑一次，且只喂 128x128 小片 + 8x64x64 时序
    r2 = eng.analyze(_changed_img())
    assert r2["changed"] is True and r2["skipped"] is False
    assert fim.calls == 1 and eng.infer_calls == 1
    assert fim.last["image"].size == (128, 128)
    assert isinstance(fim.last["temporal"], np.ndarray) and fim.last["temporal"].shape == (8, 64, 64)
    assert fim.last["temporal"].dtype == np.uint8
    assert isinstance(fim.last["ax"], np.ndarray) and fim.last["ax"].shape == (48,)
    # 裁剪框是围绕变化区域的一小片，而不是整屏
    bx0, by0, bx1, by1 = r2["crop_box"]
    side = bx1 - bx0
    assert 56 <= side <= 176 and side < 400
    # 变化区域中心落在归一化坐标 (240..310, 110..150) 附近
    rx0, ry0, rx1, ry1 = r2["region"]
    cx, cy = (rx0 + rx1) / 2, (ry0 + ry1) / 2
    assert 0.55 < cx < 0.80 and 0.30 < cy < 0.55
    assert r2["prediction"]["intent"] == "click" and r2["prediction"]["confidence"] == 0.91
    # 再喂同一张：又回到跳过
    r3 = eng.analyze(_changed_img())
    assert r3["changed"] is False and fim.calls == 1


def test_lazy_checkpoint_load_failure_is_graceful(tmp_path):
    eng = OnDemandFIM(checkpoint=tmp_path / "missing_fim.pt")
    assert eng.model_loaded is False
    r0 = eng.analyze(_base_img())  # 第一帧不触发加载
    assert r0["changed"] is False
    assert eng.load_error is None and eng.model_loaded is False
    r1 = eng.analyze(_changed_img())  # 第一次有变化才尝试加载 → 失败也不崩
    assert r1["changed"] is True and r1["prediction"] is None
    assert eng.load_error is not None and "not found" in eng.load_error.lower()
    eng2 = OnDemandFIM(fim=FakeFIM(), enabled=False)
    assert eng2.analyze(_changed_img()) is None


def test_ax_features_from_snapshot():
    snap = {"elements": [
        {"role": "AXWindow", "title": "计算器"},
        {"role": "AXButton", "title": "7"},
        {"role": "AXButton", "title": "8"},
        {"role": "AXStaticText", "value": "408"},
        {"role": "AXTextField", "value": "abc", "focused": True},
    ]}
    vec = ax_features_from_snapshot(snap)
    assert vec.shape == (48,) and vec.dtype == np.float32
    assert vec[18] == 1.0 and vec[19] == 1.0          # focused / focused_is_text
    assert abs(vec[20] - 3 / 64.0) < 1e-6             # text_len
    assert vec[0] == 1.0                              # button present
    assert vec[29] > 0                                # n_nodes
    prev = {"elements": [{"role": "AXTextField", "value": "a", "focused": True}]}
    assert ax_features_from_snapshot(snap, prev)[21] == 1.0   # text_changed
    assert np.all(ax_features_from_snapshot(None) == 0)
    assert describe_region((0.7, 0.5, 0.8, 0.6)) == "右中"
    assert describe_region((0.4, 0.4, 0.6, 0.6)) == "中央"


def test_adapter_digest_and_real_observer_integration(tmp_path):
    frames = [_base_img(320, 240), _changed_img(320, 240)]

    class FakeScreen:
        def __init__(self):
            self.captures = 0
            self.last_result = None
            self._i = 0

        def capture(self, **kwargs):
            self.captures += 1
            img = frames[min(self._i, len(frames) - 1)]
            self._i += 1
            self.last_result = {"width": img.width, "height": img.height, "path": None}
            return img

    class FakeAX:
        def __init__(self):
            self.requests = 0

        def request(self, method, params=None, **kwargs):
            self.requests += 1
            if method == "ax_snapshot":
                return {"app_name": "TestApp", "elements": [
                    {"role": "AXWindow", "title": "Test"},
                    {"role": "AXButton", "title": "OK"},
                    {"role": "AXTextField", "value": "hi", "focused": True},
                ]}
            return {}

    screen = FakeScreen()
    hook = ScreenCaptureHook(screen)
    ax_hook = AXSnapshotHook(FakeAX())
    fim = FakeFIM()
    eng = OnDemandFIM(fim=fim)
    adapter = OnDemandVideoAdapter(eng, lambda: hook.image, lambda: ax_hook.snapshot)
    threads_before = threading.active_count()
    observer = RealObserver(hook, ax_client=ax_hook, screenshot_dir=tmp_path / "shots",
                            include_base64=False, video=adapter)

    o1 = observer.observe(run_id="r", step=1, phase="pre")
    assert o1.video is not None and o1.video.get("on_demand") is True
    assert o1.video_strip_path is None                      # 不再生成抽帧条图
    assert "无明显变化" in o1.video["summary"]
    assert fim.calls == 0                                    # 第一帧没有变化 → 不推理
    assert screen.captures == 1                             # 只截了观察本身那 1 张，没有额外后台截屏

    o2 = observer.observe(run_id="r", step=1, phase="post")
    assert screen.captures == 2                             # 仍然只有每次观察 1 张
    assert fim.calls == 1                                   # 有变化 → 仅推理 1 次
    assert "按需 FIM" in o2.video["summary"] and "intent=click" in o2.video["summary"]
    assert o2.video["last_intent"] == "click" and o2.video["changes"] == 1
    assert len(o2.video["timeline"]) == 1 and o2.video["timeline"][0]["intent"] == "click"
    assert o2.video["strip_path"] is None and o2.video_strip_path is None
    assert threading.active_count() == threads_before       # 没有任何后台线程被启动
    adapter.close()


def test_general_runner_defaults_to_on_demand_fim():
    import inspect
    from services.agent import general_runner
    sig = inspect.signature(general_runner.run_task)
    assert sig.parameters["use_video"].default is False   # 旧的常驻连续视频流默认关闭
    assert sig.parameters["use_fim"].default is True      # 默认改为按需 FIM
