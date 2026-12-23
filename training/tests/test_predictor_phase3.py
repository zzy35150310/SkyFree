"""Phase 3 测试：真实采集器（dry-run + fake daemon）、切片配对、自动弱标签、去重/过滤、
Session 隔离划分、统计报告与可视化检查工具。"""

from __future__ import annotations

import base64
import io
import json
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from predictor.build_dataset import (
    auto_diff_labels,
    build_dataset,
    dhash64,
    frame_problem,
    load_raw_session,
    split_for_session,
)
from predictor.session_recorder import (
    apply_blackout,
    normalize_rects,
    record_session,
    summarize_ax,
)
from predictor.visualize_dataset import visualize_dataset


def _busy_image(seed: int = 0, size=(128, 128)) -> Image.Image:
    """有效（非纯色）图像：带网格/方块，seed 改变内容。"""
    img = Image.new("RGB", size, (235, 238, 244))
    d = ImageDraw.Draw(img)
    for i in range(0, size[0], 16):
        d.line((i, 0, i, size[1]), fill=(200, 205, 220))
    x = 10 + (seed * 13) % max(1, size[0] - 60)
    y = 14 + (seed * 7) % max(1, size[1] - 50)
    d.rectangle((x, y, x + 36, y + 24), fill=(40, 110, 220))
    d.text((6, 6), f"sample {seed}", fill=(20, 20, 30))
    return img


def _write_raw_session(root: Path, sid: str, frames: list[Image.Image], *,
                       fps: float = 5.0, meta: dict | None = None,
                       events: list[dict] | None = None,
                       timestamps: list[float] | None = None) -> Path:
    d = root / sid
    (d / "frames").mkdir(parents=True, exist_ok=True)
    recs = []
    for i, img in enumerate(frames):
        rel = f"frames/{i:06d}.jpg"
        img.save(d / rel, format="JPEG", quality=90)
        ts = timestamps[i] if timestamps else i / fps
        recs.append({"seq": i, "file": rel, "timestamp": round(ts, 6),
                     "width": img.width, "height": img.height})
    with (d / "frames.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    m = {
        "schema_version": 1, "session_id": sid, "app_name": "Finder",
        "fps": fps, "started_at": 0.0, "captured_frames": len(frames),
        "privacy_masked": False, "privacy_sensitive": False,
    }
    if meta:
        m.update(meta)
    (d / "session.json").write_text(json.dumps(m), encoding="utf-8")
    if events is not None:
        with (d / "events.jsonl").open("w", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
    return d


def test_record_session_dry_run_writes_raw_layout_and_blackout(tmp_path):
    sess = record_session(
        tmp_path, session_id="dry01", app_name="Finder", fps=5, frames=6, dry_run=True,
        privacy_exclude_rects=["0,0,320,40"],
    )
    sid = sess["session_id"]
    sdir = tmp_path / sid
    assert sess["mode"] == "dry_run" and sess["captured_frames"] == 6
    assert (sdir / "session.json").is_file()
    assert len(list((sdir / "frames").glob("*.jpg"))) == 6
    lines = (sdir / "frames.jsonl").read_text(encoding="utf-8").strip().splitlines()
    recs = [json.loads(l) for l in lines]
    assert len(recs) == 6 and recs[0]["privacy_masked"] is True
    assert abs((recs[1]["timestamp"] - recs[0]["timestamp"]) - 0.2) < 1e-3
    img = Image.open(sdir / recs[0]["file"]).convert("RGB")
    # 顶部 0..40 被涂黑
    arr = np.asarray(img)
    assert int(arr[5:35, 5:300].max()) == 0
    assert arr[80:100, 100:200].max() > 0
    events = [json.loads(l) for l in (sdir / "events.jsonl").read_text().splitlines()]
    assert events[0]["type"] == "capture_started" and events[-1]["type"] == "capture_finished"
    assert sess["privacy_masked"] is True and sess["privacy_exclude_rects"] == [[0, 0, 320, 40]]

    with pytest.raises(FileExistsError):
        record_session(tmp_path, session_id=sid, frames=2, dry_run=True)


def test_record_session_privacy_sensitive_saves_no_frames(tmp_path):
    sess = record_session(tmp_path, session_id="secret", frames=10, dry_run=True,
                          privacy_sensitive=True)
    sdir = tmp_path / "secret"
    assert sess["privacy_sensitive"] is True and sess["captured_frames"] == 0
    assert list((sdir / "frames").glob("*")) == []
    assert sess["width"] is None


def test_record_session_daemon_path_with_fake_daemon(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (180, 190, 200)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    script = tmp_path / "fake-daemon"
    script.write_text(f"""#!{sys.executable}
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id"); t = req.get("type")
    if t == "capture":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"base64": "{b64}", "mime": "image/png", "width": 32, "height": 24}}}}), flush=True)
    elif t == "ax_snapshot":
        print(json.dumps({{"id": rid, "ok": True, "result": {{"app_name": "FakeApp", "bundle_id": "com.fake", "elements": [{{"role": "AXWindow", "title": "Secret Title"}}, {{"role": "AXDialog", "title": "Modal"}}]}}}}), flush=True)
    else:
        print(json.dumps({{"id": rid, "ok": True, "result": {{}}}}), flush=True)
""", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    sess = record_session(tmp_path / "raw", session_id="fake01", app_name="FakeApp",
                          fps=20, frames=3, dry_run=False, daemon_bin=str(script),
                          event_interval_s=0.0, timeout=10.0)
    sdir = tmp_path / "raw" / "fake01"
    assert sess["mode"] == "daemon" and sess["captured_frames"] == 3
    imgs = sorted((sdir / "frames").glob("*.jpg"))
    assert len(imgs) == 3 and Image.open(imgs[0]).size == (32, 24)
    events = [json.loads(l) for l in (sdir / "events.jsonl").read_text().splitlines()]
    ui = [e for e in events if e.get("type") == "ui_state"]
    assert ui and ui[0]["app_name"] == "FakeApp"
    assert ui[0]["modal_present"] is True
    # 匿名化：不把窗口标题原文写入 events
    assert "Secret Title" not in (sdir / "events.jsonl").read_text(encoding="utf-8")
    assert len(ui[0]["window_title_hash"]) == 12


def test_blackout_helpers_and_ax_summary():
    img = Image.new("RGB", (100, 100), (200, 200, 200))
    out = apply_blackout(img, [(10, 10, 40, 30), (80, 80, 95, 95), (-5, -5, 5, 5)])
    arr = np.asarray(out)
    assert arr[15, 15].max() == 0 and arr[85, 85].max() == 0
    assert arr[50, 50].max() == 200
    # 原图不变
    assert np.asarray(img)[15, 15].max() == 200
    assert normalize_rects(["10,20,30,40", [1, 2, 3, 4]]) == [(10, 20, 30, 40), (1, 2, 3, 4)]
    info = summarize_ax({"app_name": "Safari", "elements": [
        {"role": "AXWindow", "title": "My Bank - 1234"},
        {"role": "AXButton", "focused": True},
        {"role": "AXProgressIndicator"},
    ]})
    assert info["app_name"] == "Safari" and len(info["window_title_hash"]) == 12
    assert info["loading_present"] and info["focused_role"] == "AXButton"
    assert "My Bank" not in json.dumps(info)


def test_auto_labels_and_frame_checks():
    base = Image.new("RGB", (128, 128), (110, 110, 110))
    d = ImageDraw.Draw(base)
    d.rectangle((10, 10, 60, 60), fill=(200, 200, 200))
    none_lab = auto_diff_labels(base, base)
    assert none_lab["future_change_type"] == "none"
    assert none_lab["future_intent"] == "idle" and none_lab["label_confidence"] <= 0.6

    brighter = base.copy()
    ImageDraw.Draw(brighter).rectangle((70, 70, 120, 120), fill=(250, 250, 250))
    appear = auto_diff_labels(base, brighter)
    assert appear["future_change_type"] in ("appear", "text_change")
    assert appear["future_component"] == "unknown"

    darker = Image.new("RGB", (128, 128), (110, 110, 110))
    disappear = auto_diff_labels(base, darker)
    assert disappear["future_change_type"] in ("disappear", "text_change")

    rng = np.random.default_rng(0)
    arr = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
    noise_a = Image.fromarray(arr)
    noise_b = Image.fromarray(255 - arr)
    scroll = auto_diff_labels(noise_a, noise_b)
    assert scroll["future_change_type"] == "scroll"

    assert frame_problem(Image.new("RGB", (128, 128), (0, 0, 0))) == "blank"
    assert frame_problem(Image.new("RGB", (128, 128), (128, 128, 128))) == "flat"
    assert frame_problem(Image.new("RGB", (10, 10), (128, 128, 200))) == "too_small"
    assert frame_problem(base) is None
    assert isinstance(dhash64(base), int) and dhash64(base) == dhash64(base.copy())


def test_build_dataset_from_dry_run_session(tmp_path):
    raw = tmp_path / "raw"
    record_session(raw, session_id="dry-sess-01", app_name="Finder", fps=5, frames=24, dry_run=True)
    out = tmp_path / "processed"
    stats = build_dataset(raw, out, target_fps=5.0)
    assert stats["source"] == "real_desktop" and stats["label_source"] == "weak_label"
    assert "NOT human" in stats["source_note"]
    assert stats["n_samples"] >= 4
    for name in ("labels.jsonl", "excluded.jsonl", "splits.json", "stats.json", "manifest.json"):
        assert (out / name).is_file(), name
    records = [json.loads(l) for l in (out / "labels.jsonl").read_text().splitlines() if l.strip()]
    assert len(records) == stats["n_samples"]
    splits = json.loads((out / "splits.json").read_text())
    assert splits["sessions"]["dry-sess-01"] == records[0]["split"]
    for rec in records[:3]:
        assert rec["source"] == "real_desktop"
        assert rec["label_source"] == "weak_label" and rec["label_method"] == "auto_diff"
        assert 0.0 < rec["label_confidence"] <= 0.6
        hist = np.load(out / rec["history"])
        assert hist.shape == (8, 64, 64) and hist.dtype == np.uint8
        assert Image.open(out / rec["frame"]).size == (128, 128)
        assert Image.open(out / rec["future"]).size == (128, 128)
        assert rec["labels"]["future_component"] == "unknown"
        assert 0.0 <= rec["labels"]["time_to_change"] <= 1.0
        assert rec["meta"]["label_note"].startswith("auto_diff")
        assert (out / rec["processed_ref"] / "meta.json").is_file()
    # 拒绝覆盖非空目录
    with pytest.raises(FileExistsError):
        build_dataset(raw, out, target_fps=5.0)


def test_build_dataset_filters_invalid_duplicate_and_privacy(tmp_path):
    raw = tmp_path / "raw"
    # 15 帧完全相同 -> 有效样本但重复，只剩 1 个
    same = _busy_image(0)
    _write_raw_session(raw, "dup-sess", [same.copy() for _ in range(15)])
    # 15 帧纯黑 -> 全部 invalid_frame
    black = Image.new("RGB", (128, 128), (0, 0, 0))
    _write_raw_session(raw, "black-sess", [black.copy() for _ in range(15)])
    # 敏感 Session -> privacy 排除
    _write_raw_session(raw, "secret-sess", [_busy_image(i) for i in range(15)],
                       meta={"privacy_sensitive": True})
    out = tmp_path / "processed"
    stats = build_dataset(raw, out, target_fps=5.0, dedup_hamming=2)
    assert stats["sessions"]["dup-sess"]["samples"] == 1
    assert stats["excluded"]["duplicate"] >= 1
    assert stats["sessions"]["black-sess"]["samples"] == 0
    assert stats["excluded"]["invalid_frame"] >= 1
    assert stats["excluded"]["privacy"] == 1
    assert "secret-sess" in json.loads((out / "splits.json").read_text())["sessions"]
    records = [json.loads(l) for l in (out / "labels.jsonl").read_text().splitlines() if l.strip()]
    assert all(r["session_id"] != "secret-sess" for r in records)
    excluded = [json.loads(l) for l in (out / "excluded.jsonl").read_text().splitlines() if l.strip()]
    reasons = {e["reason"] for e in excluded}
    assert {"duplicate", "invalid_frame", "privacy"} <= reasons


def test_session_split_is_deterministic_and_session_level():
    for sid in ("s1", "s2", "s3", "finder-2026", "safari-01"):
        a = split_for_session(sid, seed=42)
        b = split_for_session(sid, seed=42)
        assert a == b and a in ("train", "val", "test")
    assert split_for_session("x", 1) != "" and split_for_session("x", 2) in ("train", "val", "test")


def test_visualize_dataset_creates_contact_sheet(tmp_path):
    raw = tmp_path / "raw"
    record_session(raw, session_id="vis-sess", app_name="Finder", fps=5, frames=24, dry_run=True)
    out = tmp_path / "processed"
    build_dataset(raw, out)
    png = tmp_path / "preview.png"
    info = visualize_dataset(out, png, limit=3)
    assert png.is_file() and png.stat().st_size > 1000
    assert info["n_samples"] >= 1 and info["n_samples"] <= 3
    im = Image.open(png)
    assert im.size == (info["width"], info["height"]) and im.width > 500
    with pytest.raises(ValueError):
        visualize_dataset(out, tmp_path / "none.png", sample_ids=["does-not-exist"])