import json

import numpy as np
from PIL import Image

from synth import (
    AX_DIM, CHANGE_TYPES, COMPONENTS, IMAGE_SIZE, INTENTS, SCENARIOS, SEQ_LEN,
    SEQ_SIZE, generate_dataset, generate_sample,
)


def test_generate_sample_shapes_and_labels():
    s = generate_sample(123, scenario="confirm_dialog")
    assert s["crop"].size == (IMAGE_SIZE, IMAGE_SIZE)
    assert s["crop"].mode == "RGB"
    assert s["temporal"].shape == (SEQ_LEN, SEQ_SIZE, SEQ_SIZE)
    assert s["temporal"].dtype == np.uint8
    assert s["ax"].shape == (AX_DIM,)
    assert s["labels"] == {
        "change_type": "modal", "component": "dialog", "intent": "confirm",
    }
    assert s["labels_idx"]["intent"] == INTENTS.index("confirm")


def test_generate_sample_deterministic():
    a = generate_sample(999, scenario="type_textfield")
    b = generate_sample(999, scenario="type_textfield")
    assert a["labels"] == b["labels"]
    assert np.array_equal(np.asarray(a["crop"]), np.asarray(b["crop"]))
    assert np.array_equal(a["temporal"], b["temporal"])
    assert np.array_equal(a["ax"], b["ax"])

    c = generate_sample(1000, scenario="type_textfield")
    assert not np.array_equal(a["temporal"], c["temporal"]) or not np.array_equal(a["ax"], c["ax"])


def test_all_scenarios_valid_labels():
    for sc in SCENARIOS:
        s = generate_sample(42, scenario=sc)
        lbl = s["labels"]
        assert lbl["change_type"] in CHANGE_TYPES
        assert lbl["component"] in COMPONENTS
        assert lbl["intent"] in INTENTS


def test_dataset_generation_deterministic_and_schema(tmp_path):
    m1 = generate_dataset(tmp_path / "a", n_train=36, n_val=12, seed=11)
    m2 = generate_dataset(tmp_path / "b", n_train=36, n_val=12, seed=11)
    assert m1["content_sha256"] == m2["content_sha256"]
    assert m1["n_train"] == 36 and m1["n_val"] == 12

    lines = (tmp_path / "a" / "labels.jsonl").read_text(encoding="utf-8").strip().splitlines()
    records = [json.loads(l) for l in lines]
    assert len(records) == 48
    assert {r["split"] for r in records} == {"train", "val"}
    for r in records:
        assert len(r["ax"]) == AX_DIM
        assert r["labels"]["intent"] in INTENTS
        img = Image.open(tmp_path / "a" / r["frame"])
        assert img.size == (IMAGE_SIZE, IMAGE_SIZE)
        seq = np.load(tmp_path / "a" / r["temporal"])
        assert seq.shape == (SEQ_LEN, SEQ_SIZE, SEQ_SIZE)

    assert {r["labels"]["intent"] for r in records} == set(INTENTS)
    assert {r["labels"]["change_type"] for r in records} == set(CHANGE_TYPES)


def test_generate_dataset_idempotent_without_overwrite(tmp_path):
    m1 = generate_dataset(tmp_path / "d", n_train=18, n_val=6, seed=3)
    m2 = generate_dataset(tmp_path / "d", n_train=18, n_val=6, seed=3)
    assert m1 == m2


def test_chinese_flag_runs():
    s = generate_sample(5, scenario="type_searchbox", chinese=True)
    assert s["crop"].size == (IMAGE_SIZE, IMAGE_SIZE)
