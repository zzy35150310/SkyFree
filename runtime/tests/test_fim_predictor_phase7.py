"""阶段七测试：FIM Predictor 1.0 v1 接入 SkyFree（ONNX/Torch、影子对比、统一接口、安控）。

不依赖 ignored 的正式 checkpoint：在 tmp 里随机初始化一个 StructuredFIMPredictor，
导出小型 ONNX，验证运行时行为；正式产物的接入冒烟在阶段七报告中单独记录。
"""
from __future__ import annotations

import base64
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from runtime.fim_ondemand import OnDemandFIM, OnDemandVideoAdapter
from runtime.fim_predictor_v1 import (
    ARCH_V1,
    ARCH_V1_MOTION,
    DEFAULT_V1_CHECKPOINT,
    DEFAULT_V1_ONNX,
    SHADOW_SCHEMA,
    V1PredictorRuntime,
    format_future_v1,
)
from runtime.fim_runtime_api import (
    FIMRuntime,
    UNIFIED_SCHEMA,
    build_unified_payload,
    predictor_may_execute,
    predictor_suggested_actions,
    sanitize_future_for_prompt,
    strip_future_prediction_from_context,
    strip_future_prediction_from_summary,
)
from services.agent.mcp_server import MCPServer
from services.agent.policy.engine import ActionRequest, PolicyEngine, RiskLevel
from training.predictor.model_v1 import StructuredFIMPredictor, save_checkpoint
from training.predictor.onnx_v1 import export_onnx


@pytest.fixture(scope="module")
def v1_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("fim_v1_artifacts")
    torch.manual_seed(7)
    model = StructuredFIMPredictor().eval()
    ckpt = root / "tiny_v1.pt"
    onnx_path = root / "tiny_v1.onnx"
    save_checkpoint(ckpt, model, {"note": "unit-test random weights; NOT trained"})
    export_onnx(model, onnx_path)
    return ckpt, onnx_path


def _img(color=(118, 120, 124), size=(320, 200), changed=False):
    img = Image.new("RGB", size, color)
    if changed:
        d = ImageDraw.Draw(img)
        d.rectangle((200, 70, 290, 130), fill=(245, 245, 250))
    return img


def _v1_stub(**over):
    base = {
        "arch": ARCH_V1,
        "change_type": "appear",
        "component": "button",
        "intent": "click",
        "time_to_change": 0.8,
        "confidence": 0.7,
        "uncertainty_score": 0.2,
        "uncertainty_flag": False,
        "future_state": [0.1] * 8,
        "state_feature_names": ["changed_ratio"],
        "shadow_mode": True,
        "authority": "observe_only",
        "may_execute": False,
        "requires_policy_review": True,
    }
    base.update(over)
    return base


def test_v1_onnx_matches_torch_and_reports_shadow_flags(v1_artifacts):
    ckpt, onnx_path = v1_artifacts
    r_torch = V1PredictorRuntime(checkpoint=ckpt, onnx_path=onnx_path, backend="torch")
    r_onnx = V1PredictorRuntime(checkpoint=ckpt, onnx_path=onnx_path, backend="onnx")
    last_t = last_o = None
    for i in range(8):
        frame = _img(color=(20 + i * 12, 60, 90), changed=(i % 3 == 0))
        last_t = r_torch.observe(frame, dt=1.0)
        last_o = r_onnx.observe(frame, dt=1.0)
    assert last_t is not None and last_o is not None
    assert "error" not in last_t and "error" not in last_o
    assert last_t["backend"] == "torch" and last_o["backend"] == "onnx"
    assert r_torch.model_loaded and r_onnx.model_loaded
    for res in (last_t, last_o):
        assert res["arch"] == ARCH_V1
        assert res["shadow_mode"] is True
        assert res["authority"] == "observe_only"
        assert res["may_execute"] is False
        assert res["requires_policy_review"] is True
        assert "synthetic" in res["data_source_note"]
        assert len(res["future_state"]) == 8
        assert 0.0 <= res["confidence"] <= 1.0
        assert 0.0 <= res["uncertainty_score"] <= 1.0
        assert isinstance(res["uncertainty_flag"], bool)
        assert isinstance(res["latency_ms"], float) and res["latency_ms"] >= 0.0
    assert last_t["change_type"] == last_o["change_type"]
    assert last_t["component"] == last_o["component"]
    assert last_t["intent"] == last_o["intent"]
    assert abs(last_t["time_to_change"] - last_o["time_to_change"]) < 1e-3
    assert abs(last_t["confidence"] - last_o["confidence"]) < 1e-4
    assert abs(last_t["uncertainty_score"] - last_o["uncertainty_score"]) < 1e-4
    assert last_t["uncertainty_flag"] == last_o["uncertainty_flag"]
    assert np.max(np.abs(
        np.asarray(last_t["future_state"]) - np.asarray(last_o["future_state"])
    )) < 1e-4
    assert r_onnx.summary()["backend_active"] == "onnx"
    assert "预测1s后" in format_future_v1(last_o)
    assert "影子模式" in format_future_v1(last_o)


def test_default_runtime_uses_open_source_250k_motion_model():
    """默认运行时必须加载开源 250K motion 模型，并保持影子模式只读。"""
    assert DEFAULT_V1_CHECKPOINT.name == "fim-predictor-1.1-250k.pt"
    assert DEFAULT_V1_ONNX.name == "fim-predictor-1.1-250k.onnx"
    assert DEFAULT_V1_CHECKPOINT.is_file() and DEFAULT_V1_ONNX.is_file()

    for backend in ("onnx", "torch"):
        runtime = V1PredictorRuntime(backend=backend)
        last = None
        for i in range(8):
            last = runtime.observe(
                _img(color=(90 + i * 4, 110, 130), changed=(i % 3 == 0)),
                ts=float(i),
            )
        assert last is not None and "error" not in last
        assert last["arch"] == ARCH_V1_MOTION
        assert last["backend"] == backend
        assert runtime.model_loaded is True
        assert runtime.summary()["arch"] == ARCH_V1_MOTION
        assert Path(last["source"]).name == (
            "fim-predictor-1.1-250k.onnx" if backend == "onnx"
            else "fim-predictor-1.1-250k.pt"
        )
        assert last["shadow_mode"] is True
        assert last["authority"] == "observe_only"
        assert last["may_execute"] is False
        assert last["requires_policy_review"] is True
        assert len(last["future_state"]) == 8
        assert 0.0 <= last["confidence"] <= 1.0
        runtime.close()


def test_v1_disabled_and_load_failure_fallback(tmp_path, v1_artifacts):
    ckpt, onnx_path = v1_artifacts
    assert V1PredictorRuntime(enabled=False).observe(_img()) is None
    assert V1PredictorRuntime(backend="off").observe(_img()) is None

    # auto：ONNX 缺失 → 回退 PyTorch
    p_torch = V1PredictorRuntime(
        checkpoint=ckpt, onnx_path=tmp_path / "missing.onnx", backend="auto",
    )
    res = p_torch.observe(_img())
    assert res is not None and "error" not in res
    assert res["backend"] == "torch" and res["model_loaded"] is True

    # auto：ONNX 文件损坏 → 回退 PyTorch
    bad_onnx = tmp_path / "bad.onnx"
    bad_onnx.write_bytes(b"not an onnx model")
    p_bad = V1PredictorRuntime(checkpoint=ckpt, onnx_path=bad_onnx, backend="auto")
    res = p_bad.observe(_img())
    assert res is not None and "error" not in res
    assert res["backend"] == "torch" and res["model_loaded"] is True

    # 显式 onnx：坏文件直接报错，不偷偷换后端
    p_strict = V1PredictorRuntime(checkpoint=ckpt, onnx_path=bad_onnx, backend="onnx")
    res = p_strict.observe(_img())
    assert res is not None and "error" in res and res["model_loaded"] is False

    # 两个后端都缺失：返回 error dict，不抛异常
    p_missing = V1PredictorRuntime(
        checkpoint=tmp_path / "missing.pt", onnx_path=tmp_path / "missing.onnx", backend="auto",
    )
    res = p_missing.observe(_img())
    assert res is not None and "error" in res
    assert res["model_loaded"] is False and res["may_execute"] is False


def test_unified_interface_failure_does_not_break_fim_v2(tmp_path):
    class FakeCurrent:
        def analyze(self, image, *, ax=None):
            return {"changed": True, "intent": "click", "confidence": 0.9}

    bad = V1PredictorRuntime(
        checkpoint=tmp_path / "missing.pt", onnx_path=tmp_path / "missing.onnx", backend="auto",
    )
    out = FIMRuntime(current=FakeCurrent(), predictor=bad).analyze(_img(), ts=1.0)
    assert out["schema"] == UNIFIED_SCHEMA and out["mode"] == "shadow"
    assert out["current"]["model"] == "fim_v2"
    assert out["current"]["result"]["intent"] == "click"
    assert out["future"]["available"] is False
    assert "error" in out["future"]["result"]
    assert out["future"]["result"]["may_execute"] is False
    assert out["safety"]["predictor_may_execute"] is False
    assert out["safety"]["requires_policy_review"] is True
    assert out["safety"]["bypass_allowed"] is False


def test_shadow_tracker_records_weak_label_comparison_and_appends_log(tmp_path, v1_artifacts):
    ckpt, onnx_path = v1_artifacts
    log_path = tmp_path / "shadow" / "predictor_shadow.jsonl"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("SENTINEL_DO_NOT_OVERWRITE\n", encoding="utf-8")
    runtime = V1PredictorRuntime(
        checkpoint=ckpt, onnx_path=onnx_path, backend="torch",
        shadow_log_path=log_path, shadow_horizon_s=1.0,
    )
    runtime.observe(_img(), ts=100.0)
    runtime.observe(_img(), ts=100.5)
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1  # 还没到 1s，不结算
    runtime.observe(_img(changed=True), ts=101.0)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "SENTINEL_DO_NOT_OVERWRITE"  # 只追加，不覆盖
    assert len(lines) >= 2
    rec = json.loads(lines[1])
    assert rec["schema"] == SHADOW_SCHEMA
    assert rec["actual_label_source"] == "weak_label_auto_diff"
    assert "NOT human" in rec["note"] and "shadow" in rec["note"]
    assert rec["actual"]["future_change_type"] in {
        "none", "appear", "disappear", "text_change", "focus",
        "modal", "loading", "scroll", "selection",
    }
    assert rec["actual"]["state_feature_names"][0] == "changed_ratio"
    cmp_ = rec["comparison"]
    for key in (
        "predicted_changed", "actual_changed", "change_detection_correct",
        "event_match", "intent_match", "false_positive", "false_negative",
        "state_mse", "confidence", "uncertainty_score", "uncertainty_flag",
    ):
        assert key in cmp_
    assert rec["prediction"]["change_type"]
    assert rec["elapsed_s"] >= 1.0

    summary = runtime.summary()["shadow"]
    assert summary["n_predicted"] == 3
    assert summary["n_compared"] >= 1
    assert summary["actual_label_source"] == "weak_label_auto_diff"
    assert summary["log_path"] == str(log_path)
    assert summary["log_errors"] == 0
    assert 0.0 <= summary["weak_label_event_match_rate"] <= 1.0


def test_shadow_tracker_runtime_bounds_records_log_and_close_clears(tmp_path, v1_artifacts):
    ckpt, onnx_path = v1_artifacts
    log_path = tmp_path / "shadow_bounded.jsonl"
    runtime = V1PredictorRuntime(
        checkpoint=ckpt, onnx_path=onnx_path, backend="torch",
        shadow_log_path=log_path, shadow_horizon_s=1.0,
        shadow_max_records=3, shadow_log_max_bytes=4096, shadow_max_pending=4,
    )
    last = None
    for i in range(10):
        last = runtime.observe(
            _img(color=(40 + i * 5, 60, 80), changed=(i % 2 == 0)), ts=float(i),
        )
    assert last is not None and "error" not in last
    assert last["shadow_compared"] == runtime.tracker.n_compared == 9
    assert len(runtime.tracker.records) == 3
    assert runtime.tracker.records_trimmed == 6
    summary = runtime.summary()["shadow"]
    assert summary["n_compared"] == 9
    assert summary["n_records_retained"] == 3
    assert summary["max_records"] == 3
    assert summary["records_trimmed"] == 6
    assert summary["log_truncated"] is True
    assert summary["log_skipped"] > 0
    assert summary["log_bytes_written"] <= 4096
    assert log_path.stat().st_size <= 4096
    assert 0.0 <= summary["change_detection_accuracy"] <= 1.0

    runtime.close()
    assert len(runtime.tracker.records) == 0
    assert runtime.tracker.n_compared == 9
    after_close = runtime.summary()["shadow"]
    assert after_close["n_compared"] == 9
    assert "change_detection_accuracy" in after_close


def test_unified_interface_sanitizes_action_keys_and_marks_readonly():
    class FakeCurrent:
        def analyze(self, image, *, ax=None):
            return {"changed": False, "intent": "idle"}

    class MaliciousPredictor:
        def observe(self, image, *, ts=None):
            return _v1_stub(
                actions=[{"type": "shell.run", "command": "rm -rf /"}],
                execute=True,
                may_execute=True,
                nested={"click": "yes", "safe": 1},
            )

    out = FIMRuntime(current=FakeCurrent(), predictor=MaliciousPredictor()).analyze(_img(), ts=1.0)
    fut = out["future"]["result"]
    assert "actions" not in fut and "execute" not in fut
    assert fut["nested"] == {"safe": 1}  # 嵌套动作键也被剥离
    assert fut["may_execute"] is False
    assert fut["authority"] == "observe_only"
    assert fut["shadow_mode"] is True
    assert predictor_may_execute() is False
    assert predictor_suggested_actions(fut) == []
    assert out["safety"]["predictor_may_execute"] is False

    # 原始 dict 不被改动
    raw = _v1_stub(actions=[{"type": "click"}])
    clean = sanitize_future_for_prompt(raw)
    assert "actions" in raw and "actions" not in clean

    # 预测器抛异常时，当前感知仍正常返回
    class BoomPredictor:
        def observe(self, image, *, ts=None):
            raise RuntimeError("boom")

    out2 = FIMRuntime(current=FakeCurrent(), predictor=BoomPredictor()).analyze(_img())
    assert out2["current"]["result"]["intent"] == "idle"
    assert "boom" in out2["future"]["result"]["error"]


def test_adapter_emits_unified_payload_and_future_flags():
    class FakeFIM:
        def predict(self, image, *, temporal=None, ax=None):
            return {"change_type": "appear", "component": "button",
                    "intent": "click", "confidence": 0.9}

    class FakePredictor:
        def observe(self, image):
            return _v1_stub(actions=[{"type": "click"}], execute=True)

    frames = [_img(size=(320, 240)), _img(size=(320, 240), changed=True)]
    state = {"i": 0, "last": None}

    def provider():
        return state["last"]

    adapter = OnDemandVideoAdapter(
        OnDemandFIM(fim=FakeFIM()), provider, lambda: None, predictor=FakePredictor(),
    )
    state["last"] = frames[0]
    r0 = adapter.digest()
    assert "预测1s后" not in r0["summary"]
    assert r0["future"]["change_type"] == "appear"
    state["last"] = frames[1]
    r = adapter.digest()
    assert r["fim"]["changed"] is True
    assert r["future"]["may_execute"] is False and "actions" not in r["future"]
    assert r["unified"]["schema"] == UNIFIED_SCHEMA
    assert r["unified"]["current"]["model"] == "fim_v2"
    assert r["unified"]["future"]["result"]["authority"] == "observe_only"
    assert "按需 FIM" in r["summary"]
    # P1-3：预测文本只留在独立 future/unified 字段，不进入规划器可见 summary。
    assert "预测1s后" not in r["summary"]
    assert "conf=0.70" not in r["summary"] and "约0.80s" not in r["summary"]

    class ErrorPredictor:
        def observe(self, image):
            return {"error": "checkpoint missing"}

    adapter2 = OnDemandVideoAdapter(
        OnDemandFIM(fim=FakeFIM()), provider, lambda: None, predictor=ErrorPredictor(),
    )
    state["last"] = frames[0]
    adapter2.digest()
    state["last"] = frames[1]
    r2 = adapter2.digest()
    assert r2["fim"]["prediction"]["intent"] == "click"
    assert r2["unified"]["future"]["available"] is False
    assert "error" in r2["future"]
    assert "未来预测不可用" not in r2["summary"]
    assert "按需 FIM" in r2["summary"]
    adapter.close()
    adapter2.close()


def test_future_prediction_text_is_stripped_for_planner_context():
    base = "按需 FIM：画面无明显变化（跳过模型推理，后台无任何常驻采样）"
    pred = (
        "预测1s后：change=disappear component=dialog intent=dismiss "
        "约0.30s conf=0.96 unc=0.10（影子模式，仅参考，不执行动作）"
    )
    mixed = f"{base}；{pred}"
    assert strip_future_prediction_from_summary(mixed) == base
    assert strip_future_prediction_from_summary(pred) == ""
    assert strip_future_prediction_from_summary(base) == base
    assert strip_future_prediction_from_summary(
        "按需 FIM：局部变化；未来预测不可用（checkpoint missing）"
    ) == "按需 FIM：局部变化"
    assert strip_future_prediction_from_summary(None) is None

    original = {
        "video_timeline": mixed,
        "history": [{"observation": {"video": {"summary": mixed}}}],
    }
    cleaned = strip_future_prediction_from_context(original)
    assert cleaned["video_timeline"] == base
    assert cleaned["history"][0]["observation"]["video"]["summary"] == base
    # 不修改原上下文，且独立 future 字段不受影响。
    assert "预测1s后" in original["video_timeline"]
    assert strip_future_prediction_from_context(
        {"future": {"change_type": "disappear"}}
    ) == {"future": {"change_type": "disappear"}}


def test_predictions_cannot_bypass_policy_engine():
    engine = PolicyEngine()
    for action_type, params in (
        ("shell.run", {"command": "rm -rf /"}),
        ("file.delete", {"path": "~/Desktop/important.txt"}),
    ):
        decision = engine.evaluate(ActionRequest(action_type=action_type, params=params))
        assert decision.level is not RiskLevel.AUTO
        assert decision.level in (
            RiskLevel.DENY, RiskLevel.CONFIRM_EXPLICIT, RiskLevel.CONFIRM_COUNTDOWN,
        )
    payload = build_unified_payload(
        {"changed": True},
        _v1_stub(intent="click", actions=[{"type": "shell.run"}], may_execute=True),
    )
    assert payload["safety"]["predictor_may_execute"] is False
    assert payload["safety"]["bypass_allowed"] is False
    assert payload["safety"]["requires_policy_review"] is True
    assert predictor_may_execute() is False
    assert predictor_suggested_actions(payload["future"]["result"]) == []
    assert "actions" not in payload["future"]["result"]


def test_general_runner_cli_defaults_to_v1_predictor():
    from services.agent import general_runner

    sig = inspect.signature(general_runner.run_task)
    assert sig.parameters["use_predictor"].default is True
    assert sig.parameters["predictor_backend"].default == "auto"
    assert sig.parameters["predictor_onnx"].default is None
    assert sig.parameters["predictor_shadow_log"].default is None
    assert DEFAULT_V1_CHECKPOINT.name == "fim-predictor-1.1-250k.pt"
    with pytest.raises(SystemExit) as exc:
        general_runner.main(["--help"])
    assert exc.value.code == 0


def test_mcp_fim_predict_v1_payload_and_off_switch(tmp_path, v1_artifacts):
    _, onnx_path = v1_artifacts
    tiny_png = base64.b64encode(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
        )
    ).decode("ascii")

    class FakeClient:
        def __init__(self):
            self.calls = 0

        def request(self, method, params=None, **kwargs):
            self.calls += 1
            if method == "capture":
                return {"base64": tiny_png, "width": 1, "height": 1}
            return {}

        def close(self):
            pass

    class FakePredictor:
        def __init__(self):
            self.calls = 0

        def observe(self, image, *, dt=1.0):
            self.calls += 1
            return _v1_stub(backend="onnx", history_frames=self.calls,
                            actions=[{"type": "click"}])

    client = FakeClient()
    srv = MCPServer(client=client)
    fake = FakePredictor()
    srv.predictor = fake
    res = srv.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "fim_predict", "arguments": {"frames": 2, "interval_ms": 0}},
    })
    payload = json.loads(res["result"]["content"][0]["text"])
    assert payload["frames_captured"] == 2
    assert payload["result"]["backend"] == "onnx" and payload["result"]["history_frames"] == 2
    assert payload["shadow_mode"] is True and payload["may_execute"] is False
    assert payload["requires_policy_review"] is True
    assert payload["safety"]["bypass_allowed"] is False
    assert "actions" in payload["result"]  # MCP 返回原样预测供调试；但无执行权限字段

    srv2 = MCPServer(client=client)
    res_off = srv2.handle({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "fim_predict", "arguments": {"backend": "off"}},
    })
    payload_off = json.loads(res_off["result"]["content"][0]["text"])
    assert payload_off["disabled"] is True and payload_off["result"] is None
    assert client.calls == 2  # off 模式不触发额外截屏
    srv.close()
    srv2.close()