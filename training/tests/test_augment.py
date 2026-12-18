import numpy as np
import pytest

from augment import (
    AUGMENT_OPS, AugmentConfig, augment_frame, augment_sample, augment_temporal,
)
from dataset import FIMDataset
from synth import generate_sample


@pytest.fixture(scope="module")
def sample():
    s = generate_sample(1234, scenario="confirm_dialog")
    frame = np.asarray(s["crop"], dtype=np.uint8)
    temporal = s["temporal"]
    return frame, temporal


def test_each_op_preserves_shape_and_changes_pixels(sample):
    frame, _ = sample
    for op in AUGMENT_OPS:
        cfg = AugmentConfig(ops=(op,), strength=1.0)
        out = augment_frame(frame, np.random.RandomState(42), cfg)
        assert out.shape == frame.shape and out.dtype == np.uint8
        assert not np.array_equal(out, frame), f"{op} had no effect"


def test_augment_frame_deterministic():
    frame = np.asarray(generate_sample(77, scenario="scroll_canvas")["crop"], dtype=np.uint8)
    cfg = AugmentConfig()
    a = augment_frame(frame, np.random.RandomState(99), cfg)
    b = augment_frame(frame, np.random.RandomState(99), cfg)
    c = augment_frame(frame, np.random.RandomState(100), cfg)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_augment_temporal_shape_and_determinism(sample):
    _, temporal = sample
    a = augment_temporal(temporal, np.random.RandomState(7), AugmentConfig())
    b = augment_temporal(temporal, np.random.RandomState(7), AugmentConfig())
    assert a.shape == temporal.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_augment_sample_combined(sample):
    frame, temporal = sample
    f, t = augment_sample(frame, temporal, np.random.RandomState(3), AugmentConfig())
    assert f.shape == frame.shape and f.dtype == np.uint8
    assert t.shape == temporal.shape and t.dtype == np.uint8


def test_augment_ops_subset_and_strength():
    frame = np.asarray(generate_sample(11, scenario="type_textfield")["crop"], dtype=np.uint8)
    cfg = AugmentConfig(ops=("brightness",), p_brightness=1.0, strength=0.0)
    out = augment_frame(frame, np.random.RandomState(0), cfg)
    assert np.array_equal(out, frame)
    cfg2 = AugmentConfig(ops=("brightness",), p_brightness=1.0, strength=1.0)
    out2 = augment_frame(frame, np.random.RandomState(0), cfg2)
    assert out2.shape == frame.shape


def test_dataset_augment_enabled(tiny_dataset):
    import torch

    root, _ = tiny_dataset
    clean = FIMDataset(root, "train")
    aug1 = FIMDataset(root, "train", augment=True, augment_seed=5)
    aug2 = FIMDataset(root, "train", augment=True, augment_seed=5)
    a, b = clean[0], aug1[0]
    assert a["frame"].shape == b["frame"].shape == (3, 128, 128)
    assert a["temporal"].shape == b["temporal"].shape == (8, 64, 64)
    assert a["ax"].shape == b["ax"].shape
    assert not torch.equal(a["frame"], b["frame"])
    c = aug2[0]
    assert torch.equal(b["frame"], c["frame"]) and torch.equal(b["temporal"], c["temporal"])
    assert a["intent"].item() == b["intent"].item()
