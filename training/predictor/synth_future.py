"""Synthetic future-prediction dataset generator for FIM Predictor 1.0.

Unlike the legacy FIM v2 generator (which labels the current transition), this
writes Predictor-oriented records:
  * 8 history frames (temporal) -> 1 second later future frame (images/*.jpg);
  * labels = future transition (change_type/component/intent);
  * meta.time_to_change ∈ {0.2, 0.4, 0.6, 0.8, 1.0} for changed samples;
  * idle scenarios are boosted (weight 2x) so "no change" is learnable;
  * explicit source/label_source = "synthetic" (never human).

Output layout is compatible with ``training/predictor/future_dataset.py`` and
keeps the same keys as legacy FIM labels.jsonl where possible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from synth import (  # noqa: E402
    CHANGE_TYPES, COMPONENTS, INTENTS, IMAGE_SIZE, SCENARIOS, SEQ_LEN, SEQ_SIZE,
    generate_sample, load_real_backgrounds,
)

TTC_VALUES = (0.2, 0.4, 0.6, 0.8, 1.0)


def _weighted_scenarios(rng: random.Random, n: int, idle_boost: int = 2) -> list[str]:
    weighted: list[str] = []
    for sc in SCENARIOS:
        weighted.extend([sc] * (idle_boost if sc.startswith("idle") else 1))
    out: list[str] = []
    while len(out) < n:
        batch = list(weighted)
        rng.shuffle(batch)
        out.extend(batch)
    out = out[:n]
    rng.shuffle(out)
    return out


def _split_indices(scenarios: list[str], n_val: int, rng: random.Random) -> set[int]:
    per: dict[str, list[int]] = {}
    for i, sc in enumerate(scenarios):
        per.setdefault(sc, []).append(i)
    names = sorted(per)
    rng.shuffle(names)
    quotas = {sc: 0 for sc in names}
    remaining = min(n_val, len(scenarios))
    while remaining > 0:
        progressed = False
        for sc in names:
            if remaining == 0:
                break
            if quotas[sc] < len(per[sc]):
                quotas[sc] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    val: set[int] = set()
    for sc in names:
        val.update(per[sc][: quotas[sc]])
    return val


def generate_future_dataset(
    out_dir: str | Path,
    n_train: int = 3600,
    n_val: int = 500,
    seed: int = 901,
    chinese: bool = False,
    real_bg_dir: str | Path | None = None,
    real_ratio: float = 0.45,
    max_bg: int = 80,
    idle_boost: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        manifest = out_path / "manifest.json"
        if manifest.exists():
            return json.loads(manifest.read_text(encoding="utf-8"))
        raise FileExistsError(f"{out_path} exists and is non-empty; use overwrite=True")
    (out_path / "images").mkdir(parents=True, exist_ok=True)
    (out_path / "seq").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    total = n_train + n_val
    scenarios = _weighted_scenarios(rng, total, idle_boost=idle_boost)
    val_idx = _split_indices(scenarios, n_val, rng)

    bg_path = Path(real_bg_dir).expanduser() if real_bg_dir else None
    real_pool = load_real_backgrounds(bg_path, max_bg) if (bg_path and real_ratio > 0) else []
    mix_rng = random.Random(seed * 131 + 7)
    use_real = [bool(real_pool) and (mix_rng.random() < float(real_ratio)) for _ in range(total)]

    records: list[dict[str, Any]] = []
    hasher = hashlib.sha256()
    for i, sc in enumerate(scenarios):
        split = "val" if i in val_idx else "train"
        sample_seed = seed * 1_000_003 + i
        s = generate_sample(
            sample_seed,
            scenario=sc,
            chinese=chinese,
            bg_pool=(real_pool if use_real[i] else []),
        )
        labels = s["labels"]
        # Deterministic time-to-change label; idle stays "within 1s no change".
        t_rng = random.Random(sample_seed ^ 0x5A5A)
        ttc = 1.0 if labels["change_type"] == "none" else float(t_rng.choice(TTC_VALUES))
        sid = f"{split}_{i:06d}"
        img_rel = f"images/{sid}.jpg"
        seq_rel = f"seq/{sid}.npy"
        # JPEG keeps disk usage small (task book: use JPEG training frames).
        s["crop"].save(out_path / img_rel, format="JPEG", quality=90)
        np.save(out_path / seq_rel, s["temporal"])
        rec: dict[str, Any] = {
            "id": sid,
            "session_id": f"synth_{seed}_{i:06d}",
            "split": split,
            "source": "synthetic",
            "label_source": "synthetic",
            "label_confidence": 1.0,
            "frame": img_rel,
            "temporal": seq_rel,
            "ax": [round(float(v), 5) for v in s["ax"]],
            "labels": labels,
            "labels_idx": s["labels_idx"],
            "meta": {
                **s["meta"],
                "time_to_change": ttc,
                "dt_seconds": 1.0,
                "label_source": "synthetic",
                "label_confidence": 1.0,
            },
        }
        records.append(rec)
        hasher.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        hasher.update(s["temporal"].tobytes())

    labels_path = out_path / "labels.jsonl"
    with labels_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _count(split: str) -> int:
        return sum(1 for r in records if r["split"] == split)

    manifest: dict[str, Any] = {
        "version": 2,
        "dataset_type": "synthetic_future",
        "schema": "FIMPredictorSample-v1",
        "seed": seed,
        "n_train": _count("train"),
        "n_val": _count("val"),
        "chinese": chinese,
        "source": "synthetic",
        "label_source": "synthetic",
        "image_size": IMAGE_SIZE,
        "seq_len": SEQ_LEN,
        "seq_size": SEQ_SIZE,
        "future_frame_format": "jpeg",
        "time_to_change_values": list(TTC_VALUES),
        "idle_boost": idle_boost,
        "classes": {
            "change_type": CHANGE_TYPES,
            "component": COMPONENTS,
            "intent": INTENTS,
        },
        "scenarios": SCENARIOS,
        "real_bg_dir": str(bg_path) if bg_path else None,
        "real_ratio": float(real_ratio) if real_pool else 0.0,
        "real_count": int(sum(use_real)),
        "content_sha256": hasher.hexdigest(),
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic future dataset for FIM Predictor 1.0")
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=3600)
    p.add_argument("--n-val", type=int, default=500)
    p.add_argument("--seed", type=int, default=901)
    p.add_argument("--chinese", action="store_true")
    p.add_argument("--real-bg-dir", default=str(REPO_ROOT / "logs" / "general" / "screenshots"))
    p.add_argument("--real-ratio", type=float, default=0.45)
    p.add_argument("--max-bg", type=int, default=80)
    p.add_argument("--idle-boost", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = generate_future_dataset(
        args.out,
        n_train=args.n_train,
        n_val=args.n_val,
        seed=args.seed,
        chinese=args.chinese,
        real_bg_dir=args.real_bg_dir,
        real_ratio=args.real_ratio,
        max_bg=args.max_bg,
        idle_boost=args.idle_boost,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        k: manifest.get(k) for k in (
            "dataset_type", "n_train", "n_val", "seed", "chinese",
            "source", "label_source", "real_ratio", "real_count",
            "time_to_change_values", "idle_boost",
        )
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())