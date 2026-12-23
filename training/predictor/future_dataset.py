"""Future-frame dataset for FIM Predictor 1.0 (synthetic baseline source).

Reuses the existing FIM sample layout:
  * ``temporal`` (8,64,64 uint8): 8 frames before the change;
  * ``frame`` (128x128 RGB jpg): the frame 1 second later (existing "after" crop);
  * ``labels``: change_type / component / intent of that transition.

For the Predictor prototype the model only sees the 8 history frames and dt;
future AX features are deliberately NOT used (avoids label leakage).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SEQ_LEN = 8
SEQ_SIZE = 64
FUTURE_SIZE = 32
DEFAULT_DT = 1.0
TRAINING_DIR = Path(__file__).resolve().parents[1]


def _norm(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.float32) / 255.0 - 0.5) / 0.5


class FutureDataset(Dataset):
    """Loads existing synthetic FIM records as (history, dt) -> future state/events."""

    def __init__(
        self,
        data_dirs: str | Path | list[str | Path],
        split: str = "train",
        max_samples: int | None = None,
    ) -> None:
        if isinstance(data_dirs, (str, Path)):
            data_dirs = [data_dirs]
        self.roots = [Path(d) for d in data_dirs]
        self.records: list[dict[str, Any]] = []
        self.record_roots: list[Path] = []
        for root in self.roots:
            labels = root / "labels.jsonl"
            if not labels.exists():
                raise FileNotFoundError(f"missing labels.jsonl in {root}")
            with labels.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("split") != split:
                        continue
                    self.records.append(rec)
                    self.record_roots.append(root)
        if max_samples is not None:
            self.records = self.records[: int(max_samples)]
            self.record_roots = self.record_roots[: int(max_samples)]
        if not self.records:
            raise ValueError(f"no samples for split={split!r} in {data_dirs}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        root = self.record_roots[idx]
        temporal = np.load(root / rec["temporal"])
        if temporal.shape != (SEQ_LEN, SEQ_SIZE, SEQ_SIZE):
            raise ValueError(f"unexpected temporal shape {temporal.shape} in {rec['id']}")

        future_img = Image.open(root / rec["frame"]).convert("L")
        future_img = future_img.resize((FUTURE_SIZE, FUTURE_SIZE), Image.BILINEAR)
        future = _norm(np.asarray(future_img, dtype=np.uint8))[None, :, :]  # (1,32,32)

        li = rec["labels_idx"]
        time_to_change = float(rec.get("meta", {}).get("time_to_change", DEFAULT_DT))
        return {
            "temporal": torch.from_numpy(_norm(temporal).copy()),  # (8,64,64)
            "dt": torch.tensor([DEFAULT_DT], dtype=torch.float32),
            "future_state": torch.from_numpy(future.copy()),  # (1,32,32)
            "change_type": torch.tensor(int(li["change_type"]), dtype=torch.long),
            "component": torch.tensor(int(li["component"]), dtype=torch.long),
            "intent": torch.tensor(int(li["intent"]), dtype=torch.long),
            "time": torch.tensor(time_to_change, dtype=torch.float32),
        }


__all__ = ["DEFAULT_DT", "FUTURE_SIZE", "FutureDataset", "SEQ_LEN", "SEQ_SIZE"]