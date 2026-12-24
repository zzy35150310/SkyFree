"""最终审查审计脚本测试：只读审计的纯函数与小型端到端校验。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from predictor.final_audit import (
    audit_dataset,
    check_onnx_parity,
    run_audit,
    shadow_memory_audit,
)
from predictor.model_v1 import StructuredFIMPredictor, save_checkpoint
from predictor.onnx_v1 import export_onnx


def _make_dataset(root: Path, *, duplicate_history: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    specs = [
        ("tr0", "train", "text_change", 21),
        ("tr1", "train", "modal", 22),
        ("va0", "val", "loading", 23),
        ("va1", "val", "selection", 25),
    ]
    base_hist = np.arange(8 * 64 * 64, dtype=np.uint8).reshape(8, 64, 64) % 251
    for idx, (sid, split, change, ax_dim) in enumerate(specs):
        sdir = root / "samples" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        hist = base_hist.copy() if (duplicate_history and sid == "va0") else (
            base_hist + idx
        ).astype(np.uint8)
        np.save(sdir / "history.npy", hist)
        img = Image.new("RGB", (64, 64), (30 + idx * 40, 60, 120))
        ImageDraw.Draw(img).rectangle((5, 5, 30, 30), fill=(220, 180, 40))
        img.save(sdir / "frame.jpg", format="JPEG", quality=90)
        if duplicate_history and sid == "va0":
            # 复制一条 train 图，制造未来帧 dHash 精确重复。
            src = root / "samples" / "tr0" / "frame.jpg"
            (sdir / "frame.jpg").write_bytes(src.read_bytes())
        ax = [0.0] * 48
        ax[ax_dim] = 1.0
        rows.append({
            "id": sid, "session_id": f"session-{sid}", "split": split,
            "source": "synthetic", "label_source": "synthetic", "label_confidence": 1.0,
            "temporal": f"samples/{sid}/history.npy",
            "frame": f"samples/{sid}/frame.jpg",
            "ax": ax,
            "labels": {
                "change_type": change, "component": "unknown", "intent": "idle",
                "time_to_change": 1.0,
            },
            "labels_idx": {"change_type": 0, "component": 8, "intent": 0},
            "meta": {"bg": "synth", "scenario": change, "time_to_change": 1.0},
        })
    with (root / "labels.jsonl").open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return root


@pytest.fixture(scope="module")
def tiny_v1(tmp_path_factory):
    root = tmp_path_factory.mktemp("final_audit_v1")
    torch.manual_seed(11)
    model = StructuredFIMPredictor().eval()
    ckpt = root / "tiny.pt"
    onnx_path = root / "tiny.onnx"
    save_checkpoint(ckpt, model, {"note": "unit-test random weights; NOT trained"})
    export_onnx(model, onnx_path)
    return ckpt, onnx_path


def test_audit_dataset_detects_duplicates_static_history_and_ax_leak(tmp_path):
    data = _make_dataset(tmp_path / "data")
    out = audit_dataset(data)
    assert out["splits"] == {"train": 2, "val": 2}
    assert out["session_overlap_train_val"] == []
    assert out["exact_history_hash_overlap_train_val"] == 1
    assert out["all_8_history_frames_identical_ratio"] == {"train": 1.0, "val": 1.0}
    assert out["future_frame_dhash_overlap"]["exact"] >= 1
    assert out["ax_feature_label_rule_accuracy"]["text_changed"] == 1.0
    assert out["ax_feature_label_rule_accuracy"]["modal_present"] == 1.0
    assert out["ax_feature_label_rule_accuracy"]["loading_present"] == 1.0
    assert out["ax_feature_label_rule_accuracy"]["selection_present"] == 1.0
    assert out["real_bg_ratio"] == 0.0


def test_audit_dataset_detects_session_overlap(tmp_path):
    data = _make_dataset(tmp_path / "data")
    lines = (data / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[2])
    rec["session_id"] = json.loads(lines[0])["session_id"]
    lines[2] = json.dumps(rec, ensure_ascii=False)
    (data / "labels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = audit_dataset(data)
    assert out["session_overlap_train_val"] == ["session-tr0"]


def test_onnx_parity_helper_on_small_dataset(tmp_path, tiny_v1):
    ckpt, onnx_path = tiny_v1
    data = _make_dataset(tmp_path / "data", duplicate_history=False)
    out = check_onnx_parity(ckpt, onnx_path, data, split="val", max_samples=2)
    assert out["n_samples"] == 2
    assert out["raw_max_abs_diff_overall"] < 1e-4
    assert out["all_decoded_agree"] is True
    assert out["decoded_agreement"] == {
        "change": "2/2", "component": "2/2", "intent": "2/2", "uncertainty_flag": "2/2"
    }


def test_shadow_memory_audit_keeps_records_and_log_bounded(tiny_v1):
    ckpt, onnx_path = tiny_v1
    out = shadow_memory_audit(
        ckpt, onnx_path, n_observations=40, projected_fps=(2, 30),
        max_records=8, max_log_bytes=32768, max_pending=4,
    )
    assert out["n_compared_total"] >= out["n_observations"]
    assert out["n_records_retained"] <= out["max_records"] == 8
    assert out["records_trimmed"] > 0
    assert out["records_bounded"] is True
    assert out["log_bounded"] is True
    assert out["jsonl_bytes"] <= 32768
    assert out["log_truncated"] is True
    assert out["log_skipped"] > 0
    assert out["retained_bytes_per_record"] > 0
    assert "2fps_24h" in out["projection"]
    assert out["projection"]["2fps_24h"]["retained_records_mb"] > 0
    # 24 小时投影不再随时间线性增长：内存受 max_records 限制，日志受字节上限限制。
    assert (
        out["projection"]["2fps_24h"]["retained_records_mb"]
        == out["projection"]["30fps_24h"]["retained_records_mb"]
    )
    assert out["projection"]["30fps_24h"]["jsonl_log_mb"] <= 0.04


def test_run_audit_refuses_to_overwrite_non_empty_dir(tmp_path, tiny_v1):
    ckpt, onnx_path = tiny_v1
    data = _make_dataset(tmp_path / "data")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_audit(
            data_dir=data, real_dir=None, checkpoint=ckpt, onnx_path=onnx_path,
            out_dir=out_dir, shadow_observations=5, inference_iters=5,
        )
    assert (out_dir / "keep.txt").read_text(encoding="utf-8") == "do not overwrite"


def test_run_audit_small_end_to_end_writes_json_and_md(tmp_path, tiny_v1):
    ckpt, onnx_path = tiny_v1
    data = _make_dataset(tmp_path / "data")
    out_dir = tmp_path / "out"
    report = run_audit(
        data_dir=data, real_dir=None, checkpoint=ckpt, onnx_path=onnx_path,
        out_dir=out_dir, max_parity_samples=2, shadow_observations=12,
        inference_iters=10,
    )
    assert (out_dir / "final_audit.json").is_file()
    assert (out_dir / "final_audit.md").is_file()
    assert report["dataset_audit"]["all_8_history_frames_identical_ratio"]["val"] == 1.0
    assert report["checkpoint_eval"]["with_ax_input"]["n_samples"] == 2
    assert report["checkpoint_eval"]["runtime_zeros_ax"]["n_samples"] == 2
    assert report["onnx_parity"]["n_samples"] == 2
    assert "random_noise" in report["runtime_probe"]
    assert "2fps_24h" in report["shadow_memory"]["projection"]
    assert report["inference_stability"]["iters"] == 10