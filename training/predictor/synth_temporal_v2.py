"""FIM Predictor 1.0 修复阶段：真实时序合成数据生成器（v2）。

修复最终审查发现的两个 P0 问题：
  1. 旧 `synth_future.py` 的 8 帧历史全部是变化前静态帧（8/8 完全相同），
     当前帧却直接是变化后帧，本质是“变化分类”而不是未来预测；
  2. 旧样本把变化后的 AX 特征 `after_ax` 作为模型输入（标签泄漏），
     而运行时传全零 AX，训练/推理分布错配。

本生成器改为真正的时间序列：
  * 历史 8 帧：t = -1.4, -1.2, ..., 0.0 秒（5 FPS），最后一帧是“现在”；
  * 未来帧：t = +1.0 秒；
  * 变化事件发生在 t = time_to_change ∈ {0.2, 0.4, 0.6, 0.8, 1.0} 秒；
  * 历史帧包含逐步靠近目标控件的鼠标指针轨迹，事件时刻由轨迹位置决定，
    time_to_change 是真正可从历史推断的量（不是随机标签）；
  * 未来帧在事件发生后（changed 样本）或保持原界面（idle 样本）；
  * AX 输入固定全零，并在 manifest/每条记录中显式标注
    `ui_state_policy=zeroed_match_runtime`，与当前运行时 `observe(image)` 一致；
  * Session 级划分 + 真实背景图按 split 隔离 + 未来帧 dHash 去重（汉明距离 <= 4
    视为近重复，直接重采样），避免 train/val 重复和背景共享。

所有样本 `source=synthetic`、`label_source=synthetic`，绝不能当作真实准确率。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from synth import (  # noqa: E402
    CHANGE_TO_IDX, COMPONENT_TO_IDX, FULL_H, FULL_W, IMAGE_SIZE, INTENT_TO_IDX,
    SCENARIOS, SEQ_LEN, SEQ_SIZE, _build_sample, _rand_color, load_real_backgrounds,
)

TTC_VALUES = (0.2, 0.4, 0.6, 0.8, 1.0)
FPS = 5
FRAME_INTERVAL = 0.2
HORIZON = 1.0
HISTORY_TIMES = tuple(round(-FRAME_INTERVAL * (SEQ_LEN - 1 - i), 3) for i in range(SEQ_LEN))
DHASH_HAMMING_THRESHOLD = 4


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _lerp(a: tuple[float, float], b: tuple[float, float], frac: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac)


def _dhash(image: Image.Image, size: int = 8) -> int:
    gray = image.convert("L").resize((size + 1, size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    out = 0
    for bit in bits:
        out = (out << 1) | int(bool(bit))
    return out


def _near_duplicate(h: int, seen: list[int], threshold: int = DHASH_HAMMING_THRESHOLD) -> bool:
    return any((h ^ other).bit_count() <= threshold for other in seen)


def _make_synth_desktop_bg(session_index: int) -> Image.Image:
    """为一个合成 Session 生成固定桌面质感背景（不使用任何真实屏幕内容）。"""
    rng = random.Random(9000 + session_index * 37)
    base = _rand_color(rng, 215, 248)
    img = Image.new("RGB", (FULL_W, FULL_H), base)
    draw = ImageDraw.Draw(img)
    # 大块窗口/侧栏与几条浅色分隔线，提供非纯色的桌面纹理。
    for _ in range(4):
        x0 = rng.randint(0, FULL_W - 60)
        y0 = rng.randint(0, FULL_H - 40)
        w = rng.randint(40, 120)
        h = rng.randint(24, 70)
        col = _rand_color(rng, 225, 250)
        draw.rounded_rectangle((x0, y0, min(FULL_W - 1, x0 + w), min(FULL_H - 1, y0 + h)),
                               radius=4, fill=col, outline=(185, 185, 195), width=1)
    for _ in range(3):
        y = rng.randint(24, FULL_H - 16)
        draw.line((0, y, FULL_W, y), fill=(205, 205, 214), width=1)
    return img


def _draw_pointer(img: Image.Image, pos: tuple[float, float]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    x, y = pos
    r_out, r_in = 6, 4
    draw.ellipse((x - r_out, y - r_out, x + r_out, y + r_out), fill=(20, 20, 20))
    draw.ellipse((x - r_in, y - r_in, x + r_in, y + r_in), fill=(250, 250, 250))
    draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=(20, 20, 20))
    return out


def _pointer_track(
    sample_seed: int,
    box: tuple[int, int, int, int],
    ttc: float,
    idle: bool,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """返回 (start, rest/target, event_time)；指针在 t=-1.4 到 event_time 线性移动。"""
    rng = random.Random(sample_seed ^ 0x51A7)
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    angle = rng.uniform(0, 2 * math.pi)
    dist = rng.uniform(70.0, 110.0)
    sx = _clamp(cx + math.cos(angle) * dist, 14.0, FULL_W - 14.0)
    sy = _clamp(cy + math.sin(angle) * dist, 14.0, FULL_H - 14.0)
    start = (sx, sy)
    if idle:
        rest = (_clamp(cx + rng.uniform(-22, 22), 14.0, FULL_W - 14.0),
                _clamp(cy + rng.uniform(-22, 22), 14.0, FULL_H - 14.0))
        return start, rest, 0.0
    return start, (cx, cy), float(ttc)


def _pointer_at(t: float, start: tuple[float, float], end: tuple[float, float],
                event_time: float, idle: bool) -> tuple[float, float]:
    t_start = HISTORY_TIMES[0]
    if idle:
        frac = _clamp((t - t_start) / (0.0 - t_start), 0.0, 1.0)
        return _lerp(start, end, frac)
    denom = max(event_time - t_start, 0.2)
    frac = _clamp((t - t_start) / denom, 0.0, 1.0)
    return _lerp(start, end, frac)


def _render_temporal_sample(
    raw: dict[str, Any],
    *,
    chinese: bool,
    ttc: float,
    labels: dict[str, Any],
    sample_seed: int,
    bg_image: Image.Image | None,
) -> tuple[np.ndarray, Image.Image, dict[str, Any]]:
    before_img = raw["frames"][0]
    after_img = raw["frames"][-1]
    box = raw["box"]
    idle = labels["change_type"] == "none"
    start, end, event_time = _pointer_track(sample_seed, box, ttc, idle)

    def frame_at(t: float) -> Image.Image:
        changed = (not idle) and (t >= event_time - 1e-9)
        base = after_img if changed else before_img
        pos = _pointer_at(t, start, end, event_time, idle)
        return _draw_pointer(base, pos)

    temporal = []
    for t in HISTORY_TIMES:
        fr = frame_at(t).crop(box).convert("L").resize(
            (SEQ_SIZE, SEQ_SIZE), Image.BILINEAR
        )
        temporal.append(np.asarray(fr, dtype=np.uint8))
    temporal_arr = np.stack(temporal, axis=0)
    future = frame_at(HORIZON).crop(box).convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
    )
    info = {
        "t_start": HISTORY_TIMES[0],
        "event_time": float(event_time),
        "pointer_start": [round(start[0], 2), round(start[1], 2)],
        "pointer_end": [round(end[0], 2), round(end[1], 2)],
        "pointer_at_current": [round(v, 2) for v in _pointer_at(
            0.0, start, end, event_time, idle
        )],
        "bg": "real" if bg_image is not None else "synth",
    }
    return temporal_arr, future, info


def _split_pool(pool: list[Image.Image]) -> tuple[list[Image.Image], list[Image.Image]]:
    if len(pool) < 2:
        return pool, []
    val = pool[::5]
    val_ids = set(range(0, len(pool), 5))
    train = [im for i, im in enumerate(pool) if i not in val_ids]
    return train, val


def _balanced_scenarios(n: int, rng: random.Random) -> list[str]:
    base = list(SCENARIOS)
    rng.shuffle(base)
    out: list[str] = []
    while len(out) < n:
        out.extend(base)
    return out[:n]


def _session_counts(total: int, n_sessions: int) -> list[int]:
    base, rem = divmod(int(total), int(n_sessions))
    return [base + (1 if i < rem else 0) for i in range(n_sessions)]


def generate_temporal_dataset(
    out_dir: str | Path,
    n_train: int = 800,
    n_val: int = 200,
    seed: int = 1201,
    chinese: bool = False,
    real_bg_dir: str | Path | None = None,
    real_ratio: float = 0.45,
    max_bg: int = 80,
    samples_per_session: int = 6,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        manifest = out_path / "manifest.json"
        if manifest.exists():
            return json.loads(manifest.read_text(encoding="utf-8"))
        raise FileExistsError(f"{out_path} exists and is non-empty; use overwrite=True")
    if n_train <= 0 or n_val <= 0:
        raise ValueError("n_train and n_val must be positive")
    (out_path / "images").mkdir(parents=True, exist_ok=True)
    (out_path / "seq").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    bg_path = Path(real_bg_dir).expanduser() if real_bg_dir else None
    real_pool = load_real_backgrounds(bg_path, max_bg) if (bg_path and real_ratio > 0) else []
    train_bg_pool, val_bg_pool = _split_pool(real_pool)

    n_train_sessions = max(1, math.ceil(n_train / samples_per_session))
    n_val_sessions = max(1, math.ceil(n_val / samples_per_session))
    train_counts = _session_counts(n_train, n_train_sessions)
    val_counts = _session_counts(n_val, n_val_sessions)

    sessions: list[dict[str, Any]] = []
    global_idx = 0
    for split, n_sess, counts, pool in (
        ("train", n_train_sessions, train_counts, train_bg_pool),
        ("val", n_val_sessions, val_counts, val_bg_pool),
    ):
        scs = _balanced_scenarios(n_sess, rng)
        bg_counter = 0
        for s_idx in range(n_sess):
            if counts[s_idx] <= 0:
                continue
            use_real = bool(pool) and (rng.random() < float(real_ratio))
            if use_real:
                bg_idx_local = bg_counter % len(pool)
                bg_counter += 1
                bg_image = pool[bg_idx_local]
                bg_id = f"real_{split}_{bg_idx_local:03d}"
                bg_kind = "real"
            else:
                bg_image = _make_synth_desktop_bg(global_idx)
                bg_id = f"synth_{split}_{global_idx:04d}"
                bg_kind = "synth"
            sessions.append({
                "split": split,
                "session_index": global_idx,
                "session_id": f"{split}_sess_{global_idx:04d}",
                "scenario": scs[s_idx],
                "bg_image": bg_image,
                "bg_id": bg_id,
                "bg_kind": bg_kind,
                "count": counts[s_idx],
            })
            global_idx += 1

    records: list[dict[str, Any]] = []
    seen_hashes: list[int] = []
    rejected_attempts = 0
    hasher = hashlib.sha256()
    for sess in sessions:
        split = sess["split"]
        scenario = sess["scenario"]
        counts = sess["count"]
        for k in range(counts):
            accepted = None
            attempt = 0
            while attempt < 20:
                sample_seed = (
                    seed * 1_000_003 + sess["session_index"] * 100_003 + k * 997 + attempt
                )
                raw = _build_sample(
                    random.Random(sample_seed), scenario, chinese,
                    bg_image=sess["bg_image"],
                )
                labels = raw["labels"]
                t_rng = random.Random(sample_seed ^ 0x5A5A)
                ttc = 1.0 if labels["change_type"] == "none" else float(
                    t_rng.choice(TTC_VALUES)
                )
                temporal, future, info = _render_temporal_sample(
                    raw, chinese=chinese, ttc=ttc, labels=labels,
                    sample_seed=sample_seed, bg_image=sess["bg_image"],
                )
                h = _dhash(future)
                if _near_duplicate(h, seen_hashes):
                    rejected_attempts += 1
                    attempt += 1
                    continue
                accepted = (sample_seed, raw, labels, ttc, temporal, future, info, h)
                break
            if accepted is None:
                raise RuntimeError(
                    f"failed to generate unique sample for {sess['session_id']} #{k}"
                )
            sample_seed, raw, labels, ttc, temporal, future, info, h = accepted
            seen_hashes.append(h)
            sid = f"{split}_{sess['session_index']:04d}_{k:02d}"
            img_rel = f"images/{sid}.jpg"
            seq_rel = f"seq/{sid}.npy"
            future.save(out_path / img_rel, format="JPEG", quality=90)
            np.save(out_path / seq_rel, temporal)
            rec: dict[str, Any] = {
                "id": sid,
                "session_id": sess["session_id"],
                "split": split,
                "source": "synthetic",
                "label_source": "synthetic",
                "label_confidence": 1.0,
                "frame": img_rel,
                "temporal": seq_rel,
                # 关键修复：显式全零 AX，与运行时 observe(image) 的缺省输入一致。
                "ax": [0.0] * 48,
                "ui_state_policy": "zeroed_match_runtime",
                "labels": labels,
                "labels_idx": {
                    "change_type": CHANGE_TO_IDX[labels["change_type"]],
                    "component": COMPONENT_TO_IDX[labels["component"]],
                    "intent": INTENT_TO_IDX[labels["intent"]],
                },
                "meta": {
                    "scenario": scenario,
                    "seed": sample_seed,
                    "bg_id": sess["bg_id"],
                    "bg_kind": sess["bg_kind"],
                    "source_synth_scenario": raw["meta"]["scenario"],
                    "time_to_change": float(ttc),
                    "dt_seconds": HORIZON,
                    "frame_interval_seconds": FRAME_INTERVAL,
                    "fps": FPS,
                    "history_times": list(HISTORY_TIMES),
                    "future_time": HORIZON,
                    "label_source": "synthetic",
                    "label_confidence": 1.0,
                    **info,
                },
            }
            records.append(rec)
            hasher.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            hasher.update(temporal.tobytes())

    labels_path = out_path / "labels.jsonl"
    with labels_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    train_sessions = sorted({r["session_id"] for r in records if r["split"] == "train"})
    val_sessions = sorted({r["session_id"] for r in records if r["split"] == "val"})
    train_bgs = sorted({r["meta"]["bg_id"] for r in records if r["split"] == "train"})
    val_bgs = sorted({r["meta"]["bg_id"] for r in records if r["split"] == "val"})
    manifest: dict[str, Any] = {
        "version": 3,
        "dataset_type": "synthetic_temporal_future_v2",
        "schema": "FIMPredictorSample-v1",
        "seed": seed,
        "n_train": sum(1 for r in records if r["split"] == "train"),
        "n_val": sum(1 for r in records if r["split"] == "val"),
        "chinese": bool(chinese),
        "source": "synthetic",
        "label_source": "synthetic",
        "image_size": IMAGE_SIZE,
        "seq_len": SEQ_LEN,
        "seq_size": SEQ_SIZE,
        "fps": FPS,
        "frame_interval_seconds": FRAME_INTERVAL,
        "history_times": list(HISTORY_TIMES),
        "horizon_seconds": HORIZON,
        "time_to_change_values": list(TTC_VALUES),
        "future_frame_format": "jpeg",
        "ui_state_policy": "zeroed_match_runtime",
        "ax_features_used": False,
        "session_isolation": {
            "train_sessions": len(train_sessions),
            "val_sessions": len(val_sessions),
            "overlap": sorted(set(train_sessions) & set(val_sessions)),
        },
        "background_isolation": {
            "train_bg_count": len(train_bgs),
            "val_bg_count": len(val_bgs),
            "overlap": sorted(set(train_bgs) & set(val_bgs)),
        },
        "dedup": {
            "method": "dhash64",
            "hamming_threshold": DHASH_HAMMING_THRESHOLD,
            "rejected_attempts": rejected_attempts,
            "accepted": len(records),
        },
        "real_bg_dir": str(bg_path) if bg_path else None,
        "real_ratio": float(real_ratio) if real_pool else 0.0,
        "real_bg_pool_total": len(real_pool),
        "real_count": sum(1 for r in records if r["meta"]["bg_kind"] == "real"),
        "samples_per_session": int(samples_per_session),
        "classes": {
            "change_type": sorted(CHANGE_TO_IDX, key=CHANGE_TO_IDX.get),
            "component": sorted(COMPONENT_TO_IDX, key=COMPONENT_TO_IDX.get),
            "intent": sorted(INTENT_TO_IDX, key=INTENT_TO_IDX.get),
        },
        "scenarios": SCENARIOS,
        "content_sha256": hasher.hexdigest(),
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate temporal synthetic future dataset v2")
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--seed", type=int, default=1201)
    p.add_argument("--chinese", action="store_true")
    p.add_argument("--real-bg-dir", default=str(REPO_ROOT / "logs" / "general" / "screenshots"))
    p.add_argument("--real-ratio", type=float, default=0.45)
    p.add_argument("--max-bg", type=int, default=80)
    p.add_argument("--samples-per-session", type=int, default=6)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = generate_temporal_dataset(
        args.out,
        n_train=args.n_train, n_val=args.n_val, seed=args.seed,
        chinese=args.chinese, real_bg_dir=args.real_bg_dir,
        real_ratio=args.real_ratio, max_bg=args.max_bg,
        samples_per_session=args.samples_per_session, overwrite=args.overwrite,
    )
    print(json.dumps({
        k: manifest.get(k) for k in (
            "dataset_type", "n_train", "n_val", "seed", "chinese", "source",
            "label_source", "fps", "frame_interval_seconds", "horizon_seconds",
            "ui_state_policy", "ax_features_used", "real_count",
            "session_isolation", "background_isolation", "dedup",
        )
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())