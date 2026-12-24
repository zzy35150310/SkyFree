"""修复阶段：时序合成数据生成器 v2 的数据契约测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from predictor.fix_audit import audit_dataset  # noqa: E402
from predictor.structured_state import structured_state_target  # noqa: E402
from predictor.synth_temporal_v2 import (  # noqa: E402
    DHASH_HAMMING_THRESHOLD,
    HISTORY_TIMES,
    TTC_VALUES,
    _dhash,
    generate_temporal_dataset,
)


def _records(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line]


def test_temporal_dataset_contract(tmp_path: Path):
    out = tmp_path / "ds"
    manifest = generate_temporal_dataset(
        out, n_train=18, n_val=6, seed=123, real_ratio=0.0, max_bg=0,
        samples_per_session=3,
    )
    assert manifest["dataset_type"] == "synthetic_temporal_future_v2"
    assert manifest["n_train"] == 18 and manifest["n_val"] == 6
    assert manifest["source"] == "synthetic" and manifest["label_source"] == "synthetic"
    assert manifest["ui_state_policy"] == "zeroed_match_runtime"
    assert manifest["ax_features_used"] is False
    assert manifest["fps"] == 5
    assert manifest["horizon_seconds"] == 1.0
    assert manifest["session_isolation"]["overlap"] == []
    assert manifest["background_isolation"]["overlap"] == []
    assert manifest["dedup"]["accepted"] == 24

    recs = _records(out)
    assert len(recs) == 24
    assert {r["split"] for r in recs} == {"train", "val"}
    hashes: list[int] = []
    changed_with_motion = 0
    for r in recs:
        assert r["source"] == "synthetic" and r["label_source"] == "synthetic"
        assert r["ui_state_policy"] == "zeroed_match_runtime"
        assert len(r["ax"]) == 48 and all(v == 0.0 for v in r["ax"])
        assert r["meta"]["history_times"] == list(HISTORY_TIMES)
        assert r["meta"]["dt_seconds"] == 1.0
        assert r["meta"]["frame_interval_seconds"] == 0.2
        ttc = r["meta"]["time_to_change"]
        if r["labels"]["change_type"] == "none":
            assert ttc == 1.0
        else:
            assert ttc in TTC_VALUES
        temporal = np.load(out / r["temporal"])
        assert temporal.shape == (8, 64, 64) and temporal.dtype == np.uint8
        unique = len({frame.tobytes() for frame in temporal})
        diff = float(np.mean(np.abs(temporal[1:].astype(np.float32) - temporal[:-1].astype(np.float32))))
        assert unique > 1, f"{r['id']} history should not be fully static"
        assert diff > 0.05, f"{r['id']} consecutive frames should move"
        future = Image.open(out / r["frame"]).convert("RGB")
        assert future.size == (128, 128)
        state = structured_state_target(temporal[-1], future)
        if r["labels"]["change_type"] == "none":
            assert state[0] < 0.05, f"idle sample {r['id']} future state should be near zero"
        else:
            changed_with_motion += 1
            assert state[0] > 0.01, f"changed sample {r['id']} should change future state"
        h = _dhash(future)
        for other in hashes:
            assert (h ^ other).bit_count() > DHASH_HAMMING_THRESHOLD
        hashes.append(h)
    assert changed_with_motion > 0


def test_real_backgrounds_split_by_split(tmp_path: Path):
    bg_dir = tmp_path / "bgs"
    bg_dir.mkdir()
    for i in range(10):
        img = Image.new("RGB", (320, 240), (230 - i * 5, 235, 240))
        img.save(bg_dir / f"bg_{i:02d}.png")
    out = tmp_path / "ds_real"
    manifest = generate_temporal_dataset(
        out, n_train=12, n_val=6, seed=321, real_bg_dir=bg_dir,
        real_ratio=1.0, max_bg=10, samples_per_session=3,
    )
    assert manifest["real_count"] == 18
    assert manifest["background_isolation"]["overlap"] == []
    recs = _records(out)
    train_bgs = {r["meta"]["bg_id"] for r in recs if r["split"] == "train"}
    val_bgs = {r["meta"]["bg_id"] for r in recs if r["split"] == "val"}
    assert train_bgs and val_bgs
    assert not (train_bgs & val_bgs)
    assert all(r["meta"]["bg_kind"] == "real" for r in recs)


def test_refuses_nonempty_dir_without_manifest(tmp_path: Path):
    out = tmp_path / "busy"
    out.mkdir()
    (out / "something.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_temporal_dataset(out, n_train=6, n_val=3, samples_per_session=3)
    assert (out / "something.txt").read_text(encoding="utf-8") == "keep"


def test_fix_audit_dataset_reports_clean_splits(tmp_path: Path):
    out = tmp_path / "audit_ds"
    generate_temporal_dataset(
        out, n_train=12, n_val=6, seed=55, real_ratio=0.0, max_bg=0,
        samples_per_session=3,
    )
    audit = audit_dataset(out)
    for split in ("train", "val"):
        s = audit["splits"][split]
        assert s["history_all8_identical_ratio"] == 0.0
        assert s["history_with_motion_ratio"] == 1.0
        assert s["ax_nonzero_samples"] == 0
    assert audit["manifest_subset"]["session_isolation"]["overlap"] == []
    assert audit["manifest_subset"]["background_isolation"]["overlap"] == []
    assert audit["dedup"]["exact_duplicate_pairs_or_counts"]["cross_split"] == 0