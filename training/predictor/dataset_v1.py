"""FIM Predictor 1.0 (阶段四选定方案 B) 的训练/验证数据集。

支持两类目录：
  * synthetic future dataset：`training/data/predictor_mix_en|zh`（8 帧 temporal + 未来 frame +
    labels/labels_idx/meta.time_to_change，`source=synthetic`）；
  * processed real weak dataset：`training/data/predictor_real_phase3`（history.npy + frame + future +
    labels/meta，`source=real_desktop`、`label_source=weak_label`）。

所有样本原样保留来源字段（`source` / `label_source` / `split` / `session_id`），
由训练指标按来源分开统计；不把 synthetic 或 weak_label 当人工标注。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.model_v1 import SEQ_LEN, SEQ_SIZE, UI_DIM  # noqa: E402
from predictor.structured_state import structured_state_target  # noqa: E402
from synth import CHANGE_TO_IDX, COMPONENT_TO_IDX, INTENT_TO_IDX  # noqa: E402


def _norm_history(arr: np.ndarray) -> np.ndarray:
    return ((arr.astype(np.float32) / 255.0) - 0.5) / 0.5


def _find_frame(root: Path, rec: dict[str, Any]) -> Path:
    if rec.get("future"):
        return root / rec["future"]
    return root / rec["frame"]


def _find_history(root: Path, rec: dict[str, Any]) -> Path:
    if rec.get("temporal"):
        return root / rec["temporal"]
    if rec.get("history"):
        return root / rec["history"]
    raise KeyError(f"record {rec.get('id')} has neither temporal nor history")


class PredictorV1Dataset(Dataset):
    """(history, dt, ui) -> structured future_state + events + time."""

    def __init__(
        self,
        data_dirs: str | Path | list[str | Path],
        split: str = "train",
        max_samples: int | None = None,
        *,
        require_source: str | None = None,
        use_ui: bool = True,
    ) -> None:
        if isinstance(data_dirs, (str, Path)):
            data_dirs = [data_dirs]
        self.roots = [Path(d).resolve() for d in data_dirs]
        self.use_ui = bool(use_ui)
        self.records: list[dict[str, Any]] = []
        self.record_roots: list[Path] = []
        for root in self.roots:
            labels = root / "labels.jsonl"
            if not labels.is_file():
                raise FileNotFoundError(f"missing labels.jsonl in {root}")
            with labels.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("split") != split:
                        continue
                    if require_source and rec.get("source") != require_source:
                        continue
                    self.records.append(rec)
                    self.record_roots.append(root)
        if max_samples is not None:
            self.records = self.records[: int(max_samples)]
            self.record_roots = self.record_roots[: int(max_samples)]
        if not self.records:
            raise ValueError(f"no samples for split={split!r} in {data_dirs}")
        self._target_cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.records)

    def source_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rec in self.records:
            key = f"source={rec.get('source')}|label_source={rec.get('label_source')}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def session_summary(self) -> dict[str, int]:
        return {
            "sessions": len({r.get("session_id") for r in self.records}),
            "samples": len(self.records),
        }

    def _state_target(self, idx: int, rec: dict[str, Any], root: Path,
                      temporal_u8: np.ndarray) -> np.ndarray:
        if idx in self._target_cache:
            return self._target_cache[idx]
        future = Image.open(_find_frame(root, rec)).convert("RGB")
        # 历史最后一帧虽为 64×64，structured_state_target 会统一到 32×32。
        target = structured_state_target(temporal_u8[-1], future)
        self._target_cache[idx] = target
        return target

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        root = self.record_roots[idx]
        temporal_u8 = np.load(_find_history(root, rec))
        if temporal_u8.shape != (SEQ_LEN, SEQ_SIZE, SEQ_SIZE):
            raise ValueError(
                f"unexpected history shape {temporal_u8.shape} in {rec.get('id')}"
            )
        history = torch.from_numpy(_norm_history(temporal_u8).copy())

        meta = rec.get("meta", {})
        dt = float(meta.get("dt_seconds", rec.get("dt_seconds", 1.0)))
        dt_t = torch.tensor([dt], dtype=torch.float32)

        if self.use_ui:
            ax = rec.get("ax")
            if ax is None:
                ui = np.zeros(UI_DIM, dtype=np.float32)
            else:
                ui = np.asarray(ax, dtype=np.float32)
                if ui.shape == (UI_DIM,):
                    pass
                elif ui.size < UI_DIM:
                    padded = np.zeros(UI_DIM, dtype=np.float32)
                    padded[: ui.size] = ui.reshape(-1)
                    ui = padded
                else:
                    ui = ui.reshape(-1)[:UI_DIM]
        else:
            ui = np.zeros(UI_DIM, dtype=np.float32)
        ui_t = torch.from_numpy(ui.copy())

        li = rec.get("labels_idx")
        labels = rec.get("labels", {})
        if li is None:
            c = CHANGE_TO_IDX.get(str(labels.get("future_change_type", "none")), 0)
            comp = COMPONENT_TO_IDX.get(str(labels.get("future_component", "unknown")), 8)
            intent = INTENT_TO_IDX.get(str(labels.get("future_intent", "idle")), 0)
        else:
            c = int(li["change_type"])
            comp = int(li["component"])
            intent = int(li["intent"])

        time_to_change = float(
            meta.get("time_to_change", labels.get("time_to_change", 1.0))
        )
        state_t = torch.from_numpy(self._state_target(idx, rec, root, temporal_u8).copy())

        return {
            "history": history,
            "dt": dt_t,
            "ui_state": ui_t,
            "future_state": state_t,
            "change_type": torch.tensor(c, dtype=torch.long),
            "component": torch.tensor(comp, dtype=torch.long),
            "intent": torch.tensor(intent, dtype=torch.long),
            "time": torch.tensor(time_to_change, dtype=torch.float32),
        }


__all__ = ["PredictorV1Dataset"]