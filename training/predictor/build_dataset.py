"""Phase 3 · 把 raw/<session_id>/ 连续帧切成 FIM Predictor 1.0 训练样本。

严格按任务书 / 阶段二设计：
  * 5 FPS 原始 Session → 基准帧 t、历史 8 帧（t-1.4s..t，间隔 0.2s）、未来帧 t+1.0s；
  * 时间戳最近邻对齐，缺失超过 tolerance 的样本丢弃；
  * 自动差分基础标签，明确写 ``source=real_desktop``、``label_source=weak_label``、
    ``label_method=auto_diff``，绝不冒充 ``human``；
  * Session 级 train/val/test 划分（sha256(split_seed:session_id)），同一 Session 不跨 split；
  * 黑帧/纯色帧/损坏帧过滤、dHash 重复样本检测；
  * 输出 labels.jsonl / excluded.jsonl / splits.json / stats.json / manifest.json + 单样本目录。

不修改任何已有文件；输出目录若已存在且非空会拒绝覆盖。
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HISTORY_LEN = 8
HISTORY_SIZE = 64
INPUT_SIZE = 128
HORIZON_S = 1.0
HISTORY_INTERVAL_S = 0.2
TARGET_FPS = 5.0
PAIR_TOLERANCE_S = 0.30
DIFF_PIXEL_THRESHOLD = 18.0 / 255.0


@dataclass
class RawFrame:
    seq: int
    path: Path
    timestamp: float
    rel: str
    width: int | None = None
    height: int | None = None
    privacy_masked: bool = False


@dataclass
class RawSession:
    session_id: str
    root: Path
    meta: dict[str, Any]
    frames: list[RawFrame]
    events: list[dict[str, Any]]


def split_for_session(session_id: str, seed: int = 42) -> str:
    digest = hashlib.sha256(f"{seed}:{session_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:16], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def dhash64(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def _combined_hash(current: Image.Image, future: Image.Image) -> tuple[int, int]:
    return dhash64(current), dhash64(future)


def _hash_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return (a[0] ^ b[0]).bit_count() + (a[1] ^ b[1]).bit_count()


def frame_problem(image: Image.Image) -> str | None:
    """返回无效帧原因；有效返回 None。"""
    if image.width < 32 or image.height < 32:
        return "too_small"
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mean = float(gray.mean())
    std = float(gray.std())
    if mean < 3.0 or mean > 252.0:
        return "blank"
    if std < 1.5:
        return "flat"
    return None


def auto_diff_labels(current: Image.Image, future: Image.Image) -> dict[str, Any]:
    """基于当前帧 vs 未来帧的像素差分生成 weak label（低置信度自动标签）。"""
    cur = np.asarray(current.convert("L").resize((HISTORY_SIZE, HISTORY_SIZE), Image.BILINEAR),
                     dtype=np.float32) / 255.0
    fut = np.asarray(future.convert("L").resize((HISTORY_SIZE, HISTORY_SIZE), Image.BILINEAR),
                     dtype=np.float32) / 255.0
    diff = fut - cur
    absdiff = np.abs(diff)
    mean_abs = float(absdiff.mean())
    changed = absdiff > DIFF_PIXEL_THRESHOLD
    changed_ratio = float(changed.mean())
    bright = float((diff > DIFF_PIXEL_THRESHOLD).mean())
    dark = float((diff < -DIFF_PIXEL_THRESHOLD).mean())

    if changed_ratio < 0.008 and mean_abs < 0.006:
        change_type, intent, confidence = "none", "idle", 0.55
    elif changed_ratio > 0.45:
        change_type, intent, confidence = "scroll", "scroll", 0.45
    elif bright > 1.8 * dark and bright > 0.02:
        change_type, intent, confidence = "appear", "click", 0.40
    elif dark > 1.8 * bright and dark > 0.02:
        change_type, intent, confidence = "disappear", "dismiss", 0.40
    else:
        change_type, intent, confidence = "text_change", "type", 0.32

    return {
        "future_change_type": change_type,
        "future_component": "unknown",
        "future_intent": intent,
        "label_confidence": confidence,
        "diff": {
            "mean_abs": round(mean_abs, 6),
            "changed_ratio": round(changed_ratio, 6),
            "bright_ratio": round(bright, 6),
            "dark_ratio": round(dark, 6),
        },
    }


def _frame_changed(cur_gray: np.ndarray, other_gray: np.ndarray) -> bool:
    cur = cur_gray.astype(np.float32) / 255.0
    oth = other_gray.astype(np.float32) / 255.0
    absdiff = np.abs(oth - cur)
    return float(absdiff.mean()) >= 0.006 or float((absdiff > DIFF_PIXEL_THRESHOLD).mean()) >= 0.008


def _gray64(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L").resize((HISTORY_SIZE, HISTORY_SIZE), Image.BILINEAR),
                      dtype=np.uint8)


def _nearest(ts: list[float], target: float, lo: int = 0, hi: int | None = None) -> tuple[int, float]:
    """在 ts[lo:hi] 中找最近邻索引与距离。"""
    if hi is None:
        hi = len(ts)
    if lo >= hi:
        return -1, float("inf")
    pos = bisect.bisect_left(ts, target, lo, hi)
    candidates = []
    if pos < hi:
        candidates.append(pos)
    if pos - 1 >= lo:
        candidates.append(pos - 1)
    best_idx = min(candidates, key=lambda idx: abs(ts[idx] - target))
    return best_idx, abs(ts[best_idx] - target)


def load_raw_session(session_dir: str | Path) -> RawSession:
    root = Path(session_dir).resolve()
    meta: dict[str, Any] = {}
    meta_path = root / "session.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    session_id = str(meta.get("session_id") or root.name)
    fps = float(meta.get("fps") or TARGET_FPS)
    started_at = float(meta.get("started_at") or 0.0)

    records: list[dict[str, Any]] = []
    for name in ("frames.jsonl", "labels_pending.jsonl"):
        path = root / name
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            break

    frames: list[RawFrame] = []
    if records:
        for seq, rec in enumerate(records):
            rel = str(rec.get("file") or rec.get("frame") or "")
            if not rel:
                continue
            ts = rec.get("timestamp")
            if ts is None:
                ts = started_at + seq / max(fps, 1e-6)
            frames.append(RawFrame(
                seq=int(rec.get("seq", seq)),
                path=(root / rel).resolve(),
                timestamp=float(ts),
                rel=rel,
                width=rec.get("width"),
                height=rec.get("height"),
                privacy_masked=bool(rec.get("privacy_masked", False)),
            ))
    else:
        files = sorted([p for p in (root / "frames").glob("*")
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        for seq, p in enumerate(files):
            frames.append(RawFrame(
                seq=seq, path=p.resolve(), timestamp=started_at + seq / max(fps, 1e-6),
                rel=str(p.relative_to(root)),
            ))
    frames.sort(key=lambda f: (f.timestamp, f.seq))

    events: list[dict[str, Any]] = []
    ev_path = root / "events.jsonl"
    if ev_path.is_file():
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return RawSession(session_id=session_id, root=root, meta=meta, frames=frames, events=events)


def _session_privacy_sensitive(meta: dict[str, Any]) -> bool:
    if bool(meta.get("privacy_sensitive")):
        return True
    return str(meta.get("privacy_policy") or "").lower() in ("exclude", "sensitive", "skip")


def _select_base_indices(ts: list[float], target_fps: float) -> list[int]:
    if not ts:
        return []
    interval = 1.0 / max(target_fps, 1e-6)
    selected: list[int] = []
    next_t = ts[0]
    for i, t in enumerate(ts):
        if t + 1e-9 >= next_t:
            selected.append(i)
            next_t = t + interval
    return selected


def build_dataset(
    raw_root: str | Path,
    out_dir: str | Path,
    *,
    target_fps: float = TARGET_FPS,
    history: int = HISTORY_LEN,
    history_interval_s: float = HISTORY_INTERVAL_S,
    horizon_s: float = HORIZON_S,
    tolerance_s: float = PAIR_TOLERANCE_S,
    jpeg_quality: int = 90,
    split_seed: int = 42,
    dedup_hamming: int = 2,
    dataset_version: str | None = None,
) -> dict[str, Any]:
    raw_path = Path(raw_root).resolve()
    out_path = Path(out_dir).resolve()
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output dir: {out_path}")
    samples_root = out_path / "samples"
    samples_root.mkdir(parents=True, exist_ok=True)

    session_dirs = sorted([p for p in raw_path.iterdir() if p.is_dir()])
    dataset_version = dataset_version or time.strftime("%Y%m%d-%H%M%S")

    labels_records: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []
    splits: dict[str, str] = {}
    sessions_stats: dict[str, dict[str, Any]] = {}
    excluded_counts = {"invalid_frame": 0, "duplicate": 0, "privacy": 0, "no_frames": 0, "missing_file": 0}
    skipped = {"missing_history": 0, "missing_future": 0}
    seen_hashes: list[tuple[int, int]] = []

    for session_dir in session_dirs:
        sess = load_raw_session(session_dir)
        sid = sess.session_id
        split = split_for_session(sid, split_seed)
        splits[sid] = split
        app = str(sess.meta.get("app_name") or "unknown")
        sess_stat: dict[str, Any] = {
            "app": app, "split": split, "frames": len(sess.frames),
            "samples": 0, "excluded": 0, "skipped_missing_history": 0,
            "skipped_missing_future": 0,
        }
        sessions_stats[sid] = sess_stat

        if _session_privacy_sensitive(sess.meta):
            excluded_counts["privacy"] += 1
            sess_stat["excluded"] += 1
            excluded_records.append({
                "session_id": sid, "raw_ref": str(sess.root), "reason": "privacy",
                "detail": "session marked privacy_sensitive/exclude",
            })
            continue
        if not sess.frames:
            excluded_counts["no_frames"] += 1
            sess_stat["excluded"] += 1
            excluded_records.append({
                "session_id": sid, "raw_ref": str(sess.root), "reason": "no_frames",
                "detail": "session has no frames",
            })
            continue

        missing = [f for f in sess.frames if not f.path.is_file()]
        if missing:
            for f in missing:
                excluded_counts["missing_file"] += 1
                sess_stat["excluded"] += 1
                excluded_records.append({
                    "session_id": sid, "raw_ref": f"{sid}/{f.rel}", "reason": "missing_file",
                    "detail": "frame file missing on disk",
                })
            sess.frames = [f for f in sess.frames if f.path.is_file()]
            if not sess.frames:
                continue

        ts = [f.timestamp for f in sess.frames]
        base_indices = _select_base_indices(ts, target_fps)
        validity: dict[int, tuple[str | None, np.ndarray | None]] = {}
        gray_cache: dict[int, np.ndarray] = {}
        event_times = [float(e.get("timestamp", 0.0)) for e in sess.events]

        def _valid(idx: int) -> tuple[str | None, Image.Image | None]:
            if idx in validity:
                problem, gray = validity[idx]
                return problem, None if gray is None else _pil_from_gray_cache(idx)
            try:
                with Image.open(sess.frames[idx].path) as im:
                    img = im.convert("RGB")
                problem = frame_problem(img)
            except Exception as exc:  # noqa: BLE001
                problem = f"unreadable:{type(exc).__name__}"
                img = None
            validity[idx] = (problem, None)
            if img is not None:
                gray_cache[idx] = _gray64(img)
                _image_cache[idx] = img.copy()
            return problem, img

        def _pil_from_gray_cache(idx: int) -> Image.Image:
            return _image_cache[idx]

        _image_cache: dict[int, Image.Image] = {}

        def _get_image(idx: int) -> Image.Image:
            if idx not in _image_cache:
                with Image.open(sess.frames[idx].path) as im:
                    img = im.convert("RGB")
                _image_cache[idx] = img
                gray_cache[idx] = _gray64(img)
            return _image_cache[idx]

        for i in base_indices:
            if i + 1 >= len(ts):
                skipped["missing_future"] += 1
                sess_stat["skipped_missing_future"] += 1
                continue
            future_target = ts[i] + horizon_s
            future_idx, future_dist = _nearest(ts, future_target, lo=i + 1)
            if future_idx < 0 or future_dist > tolerance_s:
                skipped["missing_future"] += 1
                sess_stat["skipped_missing_future"] += 1
                continue

            hist_indices: list[int] = []
            hist_ok = True
            for k in range(history - 1, -1, -1):
                target = ts[i] - k * history_interval_s
                idx, dist = _nearest(ts, target, lo=0, hi=i + 1)
                if idx < 0 or dist > tolerance_s:
                    hist_ok = False
                    break
                hist_indices.append(idx)
            if not hist_ok or len(hist_indices) != history:
                skipped["missing_history"] += 1
                sess_stat["skipped_missing_history"] += 1
                continue

            # 帧有效性检查（当前/历史/未来）
            all_idx = list(dict.fromkeys(hist_indices + [future_idx]))
            bad_detail = None
            for idx in all_idx:
                problem, _ = _valid(idx)
                if problem is not None:
                    bad_detail = f"frame {idx} ({sess.frames[idx].rel}): {problem}"
                    break
            if bad_detail is not None:
                excluded_counts["invalid_frame"] += 1
                sess_stat["excluded"] += 1
                excluded_records.append({
                    "session_id": sid, "raw_ref": f"{sid}/{sess.frames[i].rel}",
                    "reason": "invalid_frame", "detail": bad_detail,
                })
                continue

            cur_img = _get_image(i)
            fut_img = _get_image(future_idx)
            hist_arr = np.stack([gray_cache[idx] for idx in hist_indices], axis=0)
            labels = auto_diff_labels(cur_img, fut_img)

            # 首次显著变化时刻：从 t 之后逐帧和当前帧比较
            change_time = horizon_s
            if labels["future_change_type"] != "none":
                cur_gray = gray_cache[i]
                earliest = None
                for j in range(i + 1, future_idx + 1):
                    if j not in gray_cache:
                        _get_image(j)
                    if _frame_changed(cur_gray, gray_cache[j]):
                        earliest = max(0.0, ts[j] - ts[i])
                        break
                if earliest is not None:
                    change_time = round(min(earliest, horizon_s), 3)
            else:
                change_time = round(horizon_s, 3)

            h_cur, h_fut = _combined_hash(cur_img.resize((INPUT_SIZE, INPUT_SIZE)),
                                          fut_img.resize((INPUT_SIZE, INPUT_SIZE)))
            if any(_hash_distance((h_cur, h_fut), seen) <= dedup_hamming for seen in seen_hashes):
                excluded_counts["duplicate"] += 1
                sess_stat["excluded"] += 1
                excluded_records.append({
                    "session_id": sid, "raw_ref": f"{sid}/{sess.frames[i].rel}",
                    "reason": "duplicate",
                    "detail": f"dhash within hamming<={dedup_hamming}",
                })
                continue
            seen_hashes.append((h_cur, h_fut))

            sample_id = f"{sid}-{i:06d}"
            sample_dir = samples_root / sample_id
            sample_dir.mkdir(parents=True, exist_ok=True)
            np.save(sample_dir / "history.npy", hist_arr.astype(np.uint8))
            cur_img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR).save(
                sample_dir / "frame.jpg", format="JPEG", quality=jpeg_quality, optimize=True)
            fut_img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR).save(
                sample_dir / "future.jpg", format="JPEG", quality=jpeg_quality, optimize=True)

            window_changed = False
            for ev, ev_t in zip(sess.events, event_times):
                if ev.get("type") == "ui_state" and bool(ev.get("window_changed")):
                    if ts[i] <= ev_t <= ts[future_idx]:
                        window_changed = True
                        break

            rec = {
                "id": sample_id,
                "session_id": sid,
                "split": split,
                "source": "real_desktop",
                "label_source": "weak_label",
                "label_method": "auto_diff",
                "label_confidence": labels["label_confidence"],
                "history": f"samples/{sample_id}/history.npy",
                "frame": f"samples/{sample_id}/frame.jpg",
                "future": f"samples/{sample_id}/future.jpg",
                "dt_seconds": horizon_s,
                "raw_ref": f"{sid}/{sess.frames[i].rel}",
                "processed_ref": f"samples/{sample_id}",
                "labels": {
                    "future_change_type": labels["future_change_type"],
                    "future_component": labels["future_component"],
                    "future_intent": labels["future_intent"],
                    "time_to_change": change_time,
                },
                "meta": {
                    "app": app,
                    "scenario": "unknown",
                    "bg": "real",
                    "window_changed": window_changed,
                    "privacy_masked": bool(sess.meta.get("privacy_masked"))
                    or any(f.privacy_masked for f in (sess.frames[i], sess.frames[future_idx])),
                    "dedup_hash": f"{h_cur:016x}{h_fut:016x}",
                    "diff": labels["diff"],
                    "timestamps": {
                        "base": round(ts[i], 6),
                        "history_first": round(ts[hist_indices[0]], 6),
                        "future": round(ts[future_idx], 6),
                    },
                    "label_note": "auto_diff weak label; NOT human confirmed",
                },
            }
            (sample_dir / "meta.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            labels_records.append(rec)
            sess_stat["samples"] += 1

    by_split = {"train": 0, "val": 0, "test": 0}
    by_change = {}
    by_intent = {}
    by_component = {}
    conf_sum = 0.0
    for rec in labels_records:
        by_split[rec["split"]] = by_split.get(rec["split"], 0) + 1
        lab = rec["labels"]
        by_change[lab["future_change_type"]] = by_change.get(lab["future_change_type"], 0) + 1
        by_intent[lab["future_intent"]] = by_intent.get(lab["future_intent"], 0) + 1
        by_component[lab["future_component"]] = by_component.get(lab["future_component"], 0) + 1
        conf_sum += float(rec["label_confidence"])
    n = len(labels_records)
    stats = {
        "schema_version": 1,
        "dataset_version": dataset_version,
        "source": "real_desktop",
        "label_source": "weak_label",
        "label_method": "auto_diff",
        "source_note": "weak auto_diff labels from real desktop frames; NOT human-annotated; NOT synthetic",
        "n_samples": n,
        "n_sessions": len(sess_stat := sessions_stats),
        "sessions_with_samples": sum(1 for s in sessions_stats.values() if s["samples"] > 0),
        "by_split": by_split,
        "by_change_type": by_change,
        "by_intent": by_intent,
        "by_component": by_component,
        "label_confidence_mean": round(conf_sum / n, 4) if n else 0.0,
        "excluded": excluded_counts,
        "skipped": skipped,
        "sessions": sessions_stats,
        "params": {
            "target_fps": target_fps,
            "history": history,
            "history_interval_s": history_interval_s,
            "horizon_s": horizon_s,
            "tolerance_s": tolerance_s,
            "jpeg_quality": jpeg_quality,
            "split_seed": split_seed,
            "dedup_hamming": dedup_hamming,
            "history_size": HISTORY_SIZE,
            "input_size": INPUT_SIZE,
        },
    }

    with (out_path / "labels.jsonl").open("w", encoding="utf-8") as f:
        for rec in labels_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_path / "excluded.jsonl").open("w", encoding="utf-8") as f:
        for rec in excluded_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out_path / "splits.json").write_text(
        json.dumps({"seed": split_seed, "rule": "sha256(seed:session_id)%100", "sessions": splits},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (out_path / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "dataset_version": dataset_version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "raw_root": str(raw_path),
        "out_dir": str(out_path),
        "input_sessions": session_dirs_names if (session_dirs_names := [d.name for d in session_dirs]) else [],
        "schema": {
            "history": "8x64x64 uint8 npy (grayscale, normalized at train time)",
            "frame": "current frame 128x128 RGB jpeg",
            "future": "future frame at +1.0s 128x128 RGB jpeg",
            "labels": ["future_change_type", "future_component", "future_intent", "time_to_change"],
        },
        "source_note": "real_desktop frames + weak auto_diff labels; NOT human-annotated; NOT synthetic",
        "params": stats["params"],
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build FIM Predictor dataset from raw desktop sessions")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=TARGET_FPS)
    p.add_argument("--history", type=int, default=HISTORY_LEN)
    p.add_argument("--history-interval", type=float, default=HISTORY_INTERVAL_S)
    p.add_argument("--horizon", type=float, default=HORIZON_S)
    p.add_argument("--tolerance", type=float, default=PAIR_TOLERANCE_S)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--dedup-hamming", type=int, default=2)
    p.add_argument("--dataset-version", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        stats = build_dataset(
            args.raw_dir, args.out, target_fps=args.fps, history=args.history,
            history_interval_s=args.history_interval, horizon_s=args.horizon,
            tolerance_s=args.tolerance, jpeg_quality=args.jpeg_quality,
            split_seed=args.split_seed, dedup_hamming=args.dedup_hamming,
            dataset_version=args.dataset_version,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "n_samples": stats["n_samples"],
        "by_split": stats["by_split"],
        "excluded": stats["excluded"],
        "skipped": stats["skipped"],
        "source": stats["source"],
        "label_source": stats["label_source"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())