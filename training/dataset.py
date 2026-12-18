"""PyTorch Dataset / DataLoader helpers for FIM synthetic (or real) data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from augment import AugmentConfig, augment_sample
from synth import (
    AX_DIM, CHANGE_TYPES, COMPONENTS, IMAGE_SIZE, INTENTS, SEQ_LEN, SEQ_SIZE,
)


def load_records(data_dir: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    path = Path(data_dir) / "labels.jsonl"
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if split is None or rec.get("split") == split:
                records.append(rec)
    return records


class FIMDataset(Dataset):
    """Loads frame crop, temporal stack and AX features from a synth/real dataset dir."""

    def __init__(self, data_dir: str | Path, split: str = "train",
                 max_samples: int | None = None, augment: bool = False,
                 augment_config: AugmentConfig | None = None, augment_seed: int = 0):
        self.root = Path(data_dir)
        self.records = load_records(self.root, split)
        if max_samples is not None:
            self.records = self.records[:max_samples]
        self.augment = augment
        self.augment_config = augment_config or AugmentConfig()
        self.augment_seed = augment_seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        img = Image.open(self.root / rec["frame"]).convert("RGB")
        if img.size != (IMAGE_SIZE, IMAGE_SIZE):
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        frame_u8 = np.asarray(img, dtype=np.uint8)

        seq_u8 = np.load(self.root / rec["temporal"]).astype(np.uint8)
        if seq_u8.shape != (SEQ_LEN, SEQ_SIZE, SEQ_SIZE):
            raise ValueError(f"unexpected temporal shape {seq_u8.shape} in {rec['id']}")
        if self.augment:
            rng = np.random.RandomState((self.augment_seed * 1_000_003 + idx) & 0x7FFFFFFF)
            frame_u8, seq_u8 = augment_sample(frame_u8, seq_u8, rng, self.augment_config)

        frame = frame_u8.astype(np.float32) / 255.0
        frame = (frame - 0.5) / 0.5
        frame_t = torch.from_numpy(frame.transpose(2, 0, 1).copy())  # (3,128,128)

        seq = seq_u8.astype(np.float32) / 255.0
        seq = (seq - 0.5) / 0.5
        temporal_t = torch.from_numpy(seq.copy())  # (8,64,64)

        ax = np.asarray(rec["ax"], dtype=np.float32)
        if ax.shape != (AX_DIM,):
            raise ValueError(f"unexpected ax shape {ax.shape} in {rec['id']}")
        ax_t = torch.from_numpy(ax.copy())

        li = rec.get("labels_idx")
        if li is None:
            labels = rec["labels"]
            li = {
                "change_type": CHANGE_TYPES.index(labels["change_type"]),
                "component": COMPONENTS.index(labels["component"]),
                "intent": INTENTS.index(labels["intent"]),
            }
        return {
            "frame": frame_t,
            "temporal": temporal_t,
            "ax": ax_t,
            "change_type": torch.tensor(li["change_type"], dtype=torch.long),
            "component": torch.tensor(li["component"], dtype=torch.long),
            "intent": torch.tensor(li["intent"], dtype=torch.long),
        }


def class_counts(records: list[dict[str, Any]], key: str, classes: list[str]) -> dict[str, int]:
    counts = {c: 0 for c in classes}
    for r in records:
        counts[r["labels"][key]] = counts.get(r["labels"][key], 0) + 1
    return counts
