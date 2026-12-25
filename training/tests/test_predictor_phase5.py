"""Phase 5 测试：数据集适配、指标、Persistence 基线、训练/断点续训与 ONNX 一致性。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from predictor.dataset_v1 import PredictorV1Dataset
from predictor.model_v1 import STRUCTURED_DIM, UI_DIM
from predictor.onnx_v1 import export_onnx
from predictor.train_v1 import (
    _loss_terms,
    evaluate,
    expected_calibration_error,
    macro_f1,
    persistence_baseline,
    parse_args,
    run_training,
)
from predictor.model_v1 import StructuredFIMPredictor
from synth import CHANGE_TYPES, COMPONENTS, INTENTS


def _make_synth_dataset(root: Path, split: str, n: int, *, seed: int = 0) -> Path:
    (root / "seq").mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        sid = f"{split}_{i:03d}"
        temporal = rng.integers(0, 256, size=(8, 64, 64), dtype=np.uint8)
        np.save(root / "seq" / f"{sid}.npy", temporal)
        frame = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
        Image.fromarray(frame).save(root / "images" / f"{sid}.jpg")
        c = i % len(CHANGE_TYPES)
        comp = i % len(COMPONENTS)
        intent = i % len(INTENTS)
        rec = {
            "id": sid, "session_id": f"synth_{seed}_{sid}", "split": split,
            "source": "synthetic", "label_source": "synthetic", "label_confidence": 1.0,
            "frame": f"images/{sid}.jpg", "temporal": f"seq/{sid}.npy",
            "ax": [float((i + j) % 3) / 2.0 for j in range(UI_DIM)],
            "labels": {
                "change_type": CHANGE_TYPES[c], "component": COMPONENTS[comp],
                "intent": INTENTS[intent],
            },
            "labels_idx": {"change_type": c, "component": comp, "intent": intent},
            "meta": {
                "time_to_change": 0.2 + 0.2 * (i % 5), "dt_seconds": 1.0,
                "label_source": "synthetic",
            },
        }
        records.append(rec)
    with (root / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return root


def test_dataset_v1_synthetic_and_real_weak_layouts(tmp_path):
    root = _make_synth_dataset(tmp_path / "synth", "train", 4, seed=1)
    _make_synth_dataset(tmp_path / "synth_val", "val", 2, seed=2)
    ds = PredictorV1Dataset(root, split="train")
    assert len(ds) == 4
    assert ds.source_summary() == {"source=synthetic|label_source=synthetic": 4}
    item = ds[0]
    assert item["history"].shape == (8, 64, 64)
    assert float(item["history"].min()) >= -1.0 and float(item["history"].max()) <= 1.0
    assert item["dt"].shape == (1,) and float(item["dt"]) == 1.0
    assert item["ui_state"].shape == (UI_DIM,)
    assert item["future_state"].shape == (STRUCTURED_DIM,)
    assert torch.all((item["future_state"] >= 0) & (item["future_state"] <= 1))
    assert item["change_type"].item() == 0 and item["component"].item() == 0
    assert abs(float(item["time"]) - 0.2) < 1e-5
    ds_no_ui = PredictorV1Dataset(root, split="train", use_ui=False)
    assert torch.all(ds_no_ui[0]["ui_state"] == 0)
    with pytest.raises(ValueError):
        PredictorV1Dataset(root, split="test")

    # 阶段三真实弱标注 processed 布局（history.npy / frame.jpg / labels 字典）
    real = tmp_path / "real"
    sd = real / "samples" / "s1"
    sd.mkdir(parents=True)
    np.save(sd / "history.npy", np.full((8, 64, 64), 120, np.uint8))
    Image.new("RGB", (128, 128), (120, 120, 120)).save(sd / "frame.jpg")
    Image.new("RGB", (128, 128), (200, 120, 120)).save(sd / "future.jpg")
    rec = {
        "id": "s1", "session_id": "real-sess", "split": "train",
        "source": "real_desktop", "label_source": "weak_label",
        "history": "samples/s1/history.npy", "frame": "samples/s1/frame.jpg",
        "future": "samples/s1/future.jpg", "dt_seconds": 1.0,
        "labels": {"future_change_type": "none", "future_component": "unknown",
                   "future_intent": "idle", "time_to_change": 1.0},
        "meta": {"time_to_change": 1.0, "dt_seconds": 1.0},
    }
    (real / "labels.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    rds = PredictorV1Dataset(real, split="train")
    assert rds.source_summary() == {"source=real_desktop|label_source=weak_label": 1}
    r = rds[0]
    assert r["history"].shape == (8, 64, 64)
    assert r["change_type"].item() == 0 and r["component"].item() == 8
    assert r["intent"].item() == 0 and float(r["time"]) == 1.0
    assert torch.all(r["ui_state"] == 0)


def test_metrics_and_persistence_baseline(tmp_path):
    assert macro_f1(np.array([0, 1, 2]), np.array([0, 1, 2]), 3) == 1.0
    assert macro_f1(np.array([0, 0, 0]), np.array([0, 1, 2]), 3) < 0.4
    assert expected_calibration_error(np.array([1.0, 1.0]), np.array([1, 1])) == 0.0
    assert expected_calibration_error(np.array([0.1, 0.1]), np.array([1, 1])) > 0.5

    root = _make_synth_dataset(tmp_path / "ds", "val", 5, seed=3)
    ds = PredictorV1Dataset(root, split="val")
    loader = DataLoader(ds, batch_size=2)
    base = persistence_baseline(loader)
    assert base["n_samples"] == 5
    # 样本 i 的 change_type = i % 9；none=0 只在 i=0 出现 -> 1/5
    assert abs(base["change_type_acc"] - 1 / 5) < 1e-6
    assert base["joint_acc"] == 0.0
    assert 0.0 <= base["state_mse"] <= 1.0
    assert base["time_mae"] > 0

    model = StructuredFIMPredictor().eval()
    metrics = evaluate(model, DataLoader(ds, batch_size=2))
    for key in (
        "state_mse", "state_acc_tol_0.15", "change_type_acc", "change_type_macro_f1",
        "component_macro_f1", "intent_macro_f1", "joint_acc", "time_mae", "time_rmse",
        "ece_change_type", "ece_joint_confidence", "uncertainty_flag_rate", "val_loss",
        "time_mae_changed",
    ):
        assert key in metrics, key
    assert metrics["n_samples"] == 5


def test_run_training_export_resume_and_no_overwrite(tmp_path):
    train_dir = _make_synth_dataset(tmp_path / "train_ds", "train", 4, seed=4)
    val_dir = _make_synth_dataset(tmp_path / "val_ds", "val", 2, seed=5)
    run_dir = tmp_path / "run"
    kwargs = dict(
        run_dir=run_dir, train_dirs=[train_dir], val_dirs=[val_dir],
        epochs=2, batch_size=2, seed=7, patience=5, threads=1,
        onnx_iters=3, latency_iters=3,
    )
    res = run_training(**kwargs)
    assert res["arch"] == "fim_predictor_1.0_structured_gru"
    assert res["parameters"] == 56341
    assert res["data"]["train_sources"] == {"source=synthetic|label_source=synthetic": 4}
    assert res["data"]["val_sources"] == {"source=synthetic|label_source=synthetic": 2}
    assert res["training"]["epochs_run"] == 2
    assert res["val"]["n_samples"] == 2
    assert res["baseline_persistence"]["n_samples"] == 2
    assert res["latency"]["onnx"]["max_abs_diff_overall"] < 1e-4
    assert res["latency"]["torch_cpu"]["median_ms"] > 0
    assert res["latency"]["onnx"]["onnx_cpu_latency"]["median_ms"] > 0
    for name in ("fim_predictor_v1_best.pt", "fim_predictor_v1_last.pt",
                 "fim_predictor_v1.onnx", "metrics.json", "train_log.jsonl"):
        assert (run_dir / name).is_file(), name
    log_lines = (run_dir / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["training"]["config"]["seed"] == 7

    # 非空目录且不 resume：拒绝覆盖
    with pytest.raises(FileExistsError):
        run_training(**dict(kwargs, epochs=1))

    # 断点续训：从 last.pt 继续第 3 轮 -> 日志追加到 3 行
    resumed = run_training(**dict(kwargs, epochs=3, resume=run_dir / "fim_predictor_v1_last.pt"))
    assert resumed["training"]["epochs_run"] == 3
    assert resumed["training"]["config"]["start_epoch"] == 2
    log_lines = (run_dir / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 3 and [json.loads(l)["epoch"] for l in log_lines] == [0, 1, 2]


def test_export_onnx_refuses_overwrite(tmp_path):
    model = StructuredFIMPredictor().eval()
    p = tmp_path / "m.onnx"
    export_onnx(model, p)
    assert p.stat().st_size > 1000
    with pytest.raises(FileExistsError):
        export_onnx(model, p)

def test_train_cli_accepts_time_objective_options():
    defaults = parse_args([])
    assert defaults.time_weight == 1.0
    assert defaults.time_changed_only is False
    assert defaults.checkpoint_metric == "val_loss"
    args = parse_args([
        "--time-weight", "3.0", "--time-changed-only",
        "--checkpoint-metric", "time_mae_changed",
    ])
    assert args.time_weight == 3.0
    assert args.time_changed_only is True
    assert args.checkpoint_metric == "time_mae_changed"


def test_run_training_time_objective_and_changed_checkpoint_metric(tmp_path):
    train_dir = _make_synth_dataset(tmp_path / "train_ds", "train", 4, seed=11)
    val_dir = _make_synth_dataset(tmp_path / "val_ds", "val", 4, seed=12)
    run_dir = tmp_path / "run_time"
    res = run_training(
        run_dir=run_dir, train_dirs=[train_dir], val_dirs=[val_dir],
        epochs=2, batch_size=2, seed=7, patience=5, threads=1,
        onnx_iters=1, latency_iters=1, export_onnx_flag=False,
        time_weight=3.0, time_changed_only=True,
        checkpoint_metric="time_mae_changed",
    )
    assert res["training"]["config"]["time_weight"] == 3.0
    assert res["training"]["config"]["time_changed_only"] is True
    assert res["training"]["config"]["checkpoint_metric"] == "time_mae_changed"
    assert res["training"]["best_score_metric"] == "time_mae_changed"
    assert "time_mae_changed" in res["val"]
    log_rows = [
        json.loads(line)
        for line in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(log_rows) == 2
    assert all(r["score_metric"] == "time_mae_changed" for r in log_rows)
    assert all("score" in r and "best_score" in r for r in log_rows)
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["training"]["best_score_metric"] == "time_mae_changed"


def test_time_changed_only_loss_is_zero_when_batch_has_no_change():
    model = StructuredFIMPredictor()
    history = torch.zeros(2, 8, 64, 64)
    out = model(history, dt=torch.ones(2), ui_state=torch.zeros(2, UI_DIM))
    batch = {
        "change_type": torch.zeros(2, dtype=torch.long),
        "component": torch.zeros(2, dtype=torch.long),
        "intent": torch.zeros(2, dtype=torch.long),
        "future_state": torch.zeros(2, STRUCTURED_DIM),
        "time": torch.ones(2),
    }
    terms = _loss_terms(out, batch, time_weight=3.0, time_changed_only=True)
    assert torch.isfinite(terms["total"])
    assert float(terms["time"].detach()) == 0.0


def test_train_cli_accepts_regularization_options():
    defaults = parse_args([])
    assert defaults.dropout is None
    assert defaults.label_smoothing == 0.0
    assert defaults.input_noise == 0.0
    args = parse_args([
        "--dropout", "0.3", "--label-smoothing", "0.08", "--input-noise", "0.02",
    ])
    assert args.dropout == 0.3
    assert args.label_smoothing == 0.08
    assert args.input_noise == 0.02


def test_run_training_regularization_options(tmp_path):
    train_dir = _make_synth_dataset(tmp_path / "train_ds", "train", 4, seed=21)
    val_dir = _make_synth_dataset(tmp_path / "val_ds", "val", 4, seed=22)
    run_dir = tmp_path / "run_reg"
    res = run_training(
        run_dir=run_dir, train_dirs=[train_dir], val_dirs=[val_dir],
        epochs=2, batch_size=2, seed=7, patience=5, threads=1,
        onnx_iters=1, latency_iters=1, export_onnx_flag=False,
        dropout=0.3, label_smoothing=0.08, input_noise=0.02,
    )
    cfg = res["training"]["config"]
    assert cfg["dropout"] == 0.3
    assert cfg["label_smoothing"] == 0.08
    assert cfg["input_noise"] == 0.02
    assert res["training"]["epochs_run"] == 2


def test_label_smoothing_changes_loss_and_stays_finite():
    torch.manual_seed(0)
    model = StructuredFIMPredictor()
    history = torch.zeros(2, 8, 64, 64)
    out = model(history, dt=torch.ones(2), ui_state=torch.zeros(2, UI_DIM))
    batch = {
        "change_type": torch.zeros(2, dtype=torch.long),
        "component": torch.zeros(2, dtype=torch.long),
        "intent": torch.zeros(2, dtype=torch.long),
        "future_state": torch.zeros(2, STRUCTURED_DIM),
        "time": torch.ones(2),
    }
    plain = _loss_terms(out, batch, label_smoothing=0.0)
    smooth = _loss_terms(out, batch, label_smoothing=0.1)
    assert torch.isfinite(smooth["total"])
    assert not torch.allclose(plain["total"], smooth["total"])
