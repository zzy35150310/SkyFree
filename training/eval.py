"""Evaluate a trained FIM checkpoint and emit a JSON/text report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import FIMDataset, load_records
from model import load_checkpoint, select_device
from synth import CHANGE_TYPES, COMPONENTS, INTENTS
from train import TASKS, evaluate

TRAINING_DIR = Path(__file__).resolve().parent
CLASSES = {"change_type": CHANGE_TYPES, "component": COMPONENTS, "intent": INTENTS}


@torch.no_grad()
def confusion_matrix(model, loader: DataLoader, device: torch.device,
                     task: str, num_classes: int) -> list[list[int]]:
    model.eval()
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for batch in loader:
        out = model(batch["frame"].to(device), batch["temporal"].to(device),
                    batch["ax"].to(device))
        preds = out[task].argmax(-1).cpu().numpy()
        tgts = batch[task].numpy()
        for p, t in zip(preds, tgts):
            cm[int(t)][int(p)] += 1
    return cm


def run_eval(checkpoint: str | Path, data_dir: str | Path, split: str = "val",
             batch_size: int = 64, device_pref: str = "auto",
             max_samples: int | None = None, report_path: str | Path | None = None
             ) -> dict[str, Any]:
    device = select_device(device_pref)
    model, meta = load_checkpoint(checkpoint, map_location="cpu")
    model = model.to(device)
    dirs = [d.strip() for d in str(data_dir).split(",") if d.strip()]
    sets = [FIMDataset(d, split, max_samples=max_samples) for d in dirs]
    sets = [s for s in sets if len(s) > 0]
    if not sets:
        raise ValueError(f"no samples for split={split!r} in {data_dir}")
    ds = sets[0] if len(sets) == 1 else torch.utils.data.ConcatDataset(sets)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    metrics = evaluate(model, loader, device, criterion=False)
    cms = {
        task: confusion_matrix(model, loader, device, task, len(CLASSES[task]))
        for task in TASKS
    }
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "data_dir": str(data_dir),
        "split": split,
        "n_samples": len(ds),
        "device": str(device),
        "checkpoint_meta": meta,
        "metrics": metrics,
        "confusion_matrices": {
            task: {"labels": CLASSES[task], "matrix": cms[task]} for task in TASKS
        },
    }
    if report_path is not None:
        p = Path(report_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def print_report(report: dict[str, Any]) -> None:
    m = report["metrics"]
    print(f"Checkpoint: {report['checkpoint']}")
    print(f"Split: {report['split']}  samples: {report['n_samples']}  device: {report['device']}")
    for task in TASKS:
        print(f"  {task:12s} acc={m[f'{task}_acc']:.4f}  macro_f1={m[f'{task}_macro_f1']:.4f}")
    if "joint_acc" in m:
        print(f"  joint_acc={m['joint_acc']:.4f}  confidence_mean={m['confidence_mean']:.4f} "
              f"ece={m['ece']:.4f}")
    for task in TASKS:
        cm = report["confusion_matrices"][task]
        print(f"\n{task} confusion matrix (rows=true, cols=pred):")
        labels = cm["labels"]
        print("            " + " ".join(f"{l[:6]:>6s}" for l in labels))
        for lbl, row in zip(labels, cm["matrix"]):
            print(f"{lbl[:11]:>11s} " + " ".join(f"{v:6d}" for v in row))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a FIM checkpoint")
    p.add_argument("--checkpoint", default=str(TRAINING_DIR / "checkpoints" / "fim.pt"))
    p.add_argument("--data-dir", default=str(TRAINING_DIR / "data" / "synth"))
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--report", default=str(TRAINING_DIR / "outputs" / "eval_report.json"))
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = run_eval(args.checkpoint, args.data_dir, args.split, args.batch_size,
                      args.device, args.max_samples, args.report)
    print_report(report)
    print(f"\nReport written to {args.report}")


if __name__ == "__main__":
    main()
