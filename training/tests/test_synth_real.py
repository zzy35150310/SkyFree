"""真实截图背景合成数据测试（v2 数据改造）。"""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from synth import (
    AX_DIM, IMAGE_SIZE, SCENARIOS, SEQ_LEN, SEQ_SIZE,
    generate_dataset, generate_sample, load_real_backgrounds,
)


def _make_bg_dir(tmp_path):
    bg_dir = tmp_path / "bgs"
    bg_dir.mkdir()
    for i, color in enumerate([(24, 28, 40), (235, 238, 244), (60, 90, 120)]):
        img = Image.new("RGB", (320, 220), color)
        d = ImageDraw.Draw(img)
        for k in range(6):
            d.rectangle((20 + k * 42, 30 + (k % 3) * 30, 46 + k * 42, 52 + (k % 3) * 30),
                        fill=(180 - k * 15, 120 + k * 10, 90 + k * 20))
        img.save(bg_dir / f"shot_{i}.png")
    return bg_dir


def test_real_background_composite_keeps_labels_and_shapes(tmp_path):
    bg_dir = _make_bg_dir(tmp_path)
    pool = load_real_backgrounds(bg_dir, max_n=8)
    assert len(pool) == 3
    a = generate_sample(4242, scenario="confirm_dialog", bg_pool=pool)
    b = generate_sample(4242, scenario="confirm_dialog", bg_pool=pool)
    c = generate_sample(4242, scenario="confirm_dialog")  # 无背景的旧路径
    assert a["meta"]["bg"] == "real" and c["meta"]["bg"] == "synth"
    assert a["labels"] == {"change_type": "modal", "component": "dialog", "intent": "confirm"}
    assert a["crop"].size == (IMAGE_SIZE, IMAGE_SIZE)
    assert a["temporal"].shape == (SEQ_LEN, SEQ_SIZE, SEQ_SIZE) and a["temporal"].dtype == np.uint8
    assert a["ax"].shape == (AX_DIM,)
    # 同种子可复现
    assert np.array_equal(np.asarray(a["crop"]), np.asarray(b["crop"]))
    assert np.array_equal(a["temporal"], b["temporal"])
    # 合成背景与纯色背景明显不同
    assert not np.array_equal(np.asarray(a["crop"]), np.asarray(c["crop"]))
    for sc in SCENARIOS[:6]:
        s = generate_sample(77, scenario=sc, bg_pool=pool)
        assert s["crop"].size == (IMAGE_SIZE, IMAGE_SIZE)


def test_generate_dataset_mixes_real_backgrounds(tmp_path):
    bg_dir = _make_bg_dir(tmp_path)
    out = tmp_path / "mix"
    m = generate_dataset(out, n_train=12, n_val=6, seed=9, overwrite=True,
                         real_bg_dir=bg_dir, real_ratio=1.0, max_bg=8)
    assert m["real_count"] == 18 and m["real_ratio"] == 1.0
    recs = [json.loads(l) for l in (out / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 18
    assert all(r["meta"]["bg"] == "real" for r in recs)
    # ratio=0 时不使用真实背景
    out2 = tmp_path / "plain"
    m2 = generate_dataset(out2, n_train=6, n_val=3, seed=9, overwrite=True,
                          real_bg_dir=bg_dir, real_ratio=0.0)
    assert m2["real_count"] == 0 and m2["real_ratio"] == 0.0
    recs2 = [json.loads(l) for l in (out2 / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["meta"]["bg"] == "synth" for r in recs2)
