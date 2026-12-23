"""Phase 3 · 数据集可视化检查工具（contact sheet）。

读取 processed 数据集的 labels.jsonl，把每个样本的 8 帧历史 + 当前帧 + 未来帧
拼成一张 PNG 检查图，并打印标签/置信度/时间信息。只读，不修改数据集。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CELL = 72
PAD = 6
HEADER = 22
COLS = 10  # 8 history + current + future


def _to_rgb(img: Image.Image, size: int = CELL) -> Image.Image:
    return img.convert("RGB").resize((size, size), Image.BILINEAR)


def _load_sample(data_dir: Path, rec: dict[str, Any]) -> list[Image.Image]:
    hist_path = data_dir / rec["history"]
    hist = np.load(hist_path)
    if hist.ndim != 3 or hist.shape[1:] != (64, 64):
        raise ValueError(f"unexpected history shape {hist.shape} in {hist_path}")
    frames = [Image.fromarray(hist[i].astype(np.uint8), mode="L") for i in range(hist.shape[0])]
    frames.append(Image.open(data_dir / rec["frame"]))
    frames.append(Image.open(data_dir / rec["future"]))
    return [_to_rgb(f) for f in frames]


def visualize_dataset(
    data_dir: str | Path,
    out_png: str | Path,
    *,
    limit: int = 8,
    sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    root = Path(data_dir).resolve()
    labels_path = root / "labels.jsonl"
    if not labels_path.is_file():
        raise FileNotFoundError(f"missing labels.jsonl in {root}")
    records: list[dict[str, Any]] = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if sample_ids:
        wanted = set(sample_ids)
        records = [r for r in records if r.get("id") in wanted]
    records = records[: max(0, int(limit))]
    if not records:
        raise ValueError("no samples to visualize")

    row_h = HEADER + CELL + PAD
    width = PAD + COLS * (CELL + PAD)
    height = PAD + len(records) * row_h
    canvas = Image.new("RGB", (width, height), (250, 251, 255))
    draw = ImageDraw.Draw(canvas)

    for row, rec in enumerate(records):
        y0 = PAD + row * row_h
        labels = rec.get("labels") or {}
        meta = rec.get("meta") or {}
        title = (
            f"{rec.get('id')} | split={rec.get('split')} | "
            f"{labels.get('future_change_type')}/{labels.get('future_component')}/"
            f"{labels.get('future_intent')} t={labels.get('time_to_change')} "
            f"conf={rec.get('label_confidence')} src={rec.get('label_source')} "
            f"app={meta.get('app')} dedup={str(meta.get('dedup_hash'))[:12]}"
        )
        draw.text((PAD, y0 + 4), title, fill=(20, 30, 60))
        frames = _load_sample(root, rec)
        for col, frame in enumerate(frames):
            x0 = PAD + col * (CELL + PAD)
            y0_img = y0 + HEADER
            canvas.paste(frame, (x0, y0_img))
            border = (220, 40, 60) if col == len(frames) - 1 else (180, 190, 210)
            draw.rectangle((x0, y0_img, x0 + CELL - 1, y0_img + CELL - 1), outline=border, width=1)
            if col == len(frames) - 2:
                draw.rectangle((x0 + 2, y0_img + 2, x0 + 2 + 28, y0_img + 14), fill=(37, 99, 235))
                draw.text((x0 + 5, y0_img + 3), "now", fill=(255, 255, 255))
            if col == len(frames) - 1:
                draw.rectangle((x0 + 2, y0_img + 2, x0 + 2 + 34, y0_img + 14), fill=(220, 40, 60))
                draw.text((x0 + 5, y0_img + 3), "+1.0s", fill=(255, 255, 255))

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return {
        "out_png": str(out_path),
        "n_samples": len(records),
        "width": width,
        "height": height,
        "sample_ids": [r.get("id") for r in records],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize processed FIM Predictor samples")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True, help="output contact sheet PNG")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--ids", default=None, help="comma-separated sample ids")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        info = visualize_dataset(
            args.data_dir, args.out, limit=args.limit,
            sample_ids=[s.strip() for s in args.ids.split(",")] if args.ids else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())