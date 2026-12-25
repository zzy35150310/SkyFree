"""修复阶段 9：只读诊断 checkpoint 在 synthetic train/val 上的拟合差距。

用法示例：
  training/.venv/bin/python training/predictor/gap_probe_v1.py \
    --data-dir training/data/predictor_temporal_v2_small \
    --checkpoint training/outputs/predictor/v1_fix9_250k_timeobj_valloss_e30/fim_predictor_v1_best.pt \
    --out training/outputs/predictor/v1_fix9_gap_probe/fix9_valloss.json

只读，不修改任何数据、标签或划分；输出仅供诊断，不代表真实世界准确率。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.dataset_v1 import PredictorV1Dataset  # noqa: E402
from predictor.model_v1 import (  # noqa: E402
    DEFAULT_UNCERTAINTY_THRESHOLD,
    compute_uncertainty,
    load_checkpoint,
)


def probe_split(model: Any, data_dir: Path, split: str) -> dict[str, Any]:
    ds = PredictorV1Dataset(data_dir, split=split, use_ui=False)
    joint = 0
    change = 0
    conf: list[float] = []
    score: list[float] = []
    flags: list[bool] = []
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds[i]
            out = model(
                b["history"].unsqueeze(0),
                dt=b["dt"].reshape(1),
                ui_state=b["ui_state"].unsqueeze(0),
            )
            un = compute_uncertainty(
                out["change_type"], out["component"], out["intent"],
                out["time"], out["time_sigma"], out["confidence_logit"],
                threshold=DEFAULT_UNCERTAINTY_THRESHOLD,
            )
            c_ok = int(out["change_type"][0].argmax()) == int(b["change_type"])
            j_ok = (
                c_ok
                and int(out["component"][0].argmax()) == int(b["component"])
                and int(out["intent"][0].argmax()) == int(b["intent"])
            )
            change += int(c_ok)
            joint += int(j_ok)
            conf.append(float(un["confidence"][0]))
            score.append(float(un["uncertainty_score"][0]))
            flags.append(bool(un["uncertainty_flag"][0]))
    n = len(ds)
    return {
        "split": split,
        "n": n,
        "joint_acc": round(joint / n, 6) if n else 0.0,
        "change_acc": round(change / n, 6) if n else 0.0,
        "mean_confidence": round(float(np.mean(conf)), 6) if n else 0.0,
        "mean_uncertainty_score": round(float(np.mean(score)), 6) if n else 0.0,
        "uncertainty_flag_rate": round(float(np.mean(flags)), 6) if n else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Read-only synthetic train/val gap probe")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="", help="optional new JSON path; must not exist")
    args = p.parse_args(argv)
    out = Path(args.out).resolve() if args.out else None
    if out is not None and out.exists():
        raise FileExistsError(f"output already exists: {out}")
    model, meta = load_checkpoint(Path(args.checkpoint).resolve())
    model.eval()
    data_dir = Path(args.data_dir).resolve()
    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "data_dir": str(data_dir),
        "note": "synthetic diagnostic only; NOT real-world accuracy; no data/labels/splits changed",
        "splits": {
            "train": probe_split(model, data_dir, "train"),
            "val": probe_split(model, data_dir, "val"),
        },
    }
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())