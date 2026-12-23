"""Training loop for the Frame Intent Model (FIM).

Usage:
    python training/train.py --data-dir training/data/synth --epochs 4 \
        --out training/checkpoints/fim.pt --metrics training/metrics.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import FIMDataset, load_records
from model import (
    FIMModel, NUM_CHANGE, NUM_COMPONENT, NUM_INTENT,
    count_parameters, save_checkpoint, select_device,
)
from synth import generate_dataset

TRAINING_DIR = Path(__file__).resolve().parent
TASKS = ("change_type", "component", "intent")
NUM_CLASSES = {"change_type": NUM_CHANGE, "component": NUM_COMPONENT, "intent": NUM_INTENT}
TASK_LOSS_WEIGHTS = {"change_type": 1.0, "component": 1.0, "intent": 1.5}
CONF_LOSS_WEIGHT = 0.2


def compute_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
                 label_smoothing: float = 0.05) -> tuple[torch.Tensor, dict[str, float]]:
    total = torch.zeros((), device=out["intent"].device)
    parts: dict[str, float] = {}
    correct = torch.ones_like(batch["intent"], dtype=torch.bool)
    for task in TASKS:
        logits = out[task]
        target = batch[task]
        loss = F.cross_entropy(logits, target, label_smoothing=label_smoothing)
        total = total + TASK_LOSS_WEIGHTS[task] * loss
        parts[f"loss_{task}"] = float(loss.detach().item())
        correct &= logits.argmax(-1).eq(target)
    conf_target = correct.float().unsqueeze(-1)
    conf_loss = F.binary_cross_entropy_with_logits(out["confidence_logit"], conf_target)
    total = total + CONF_LOSS_WEIGHT * conf_loss
    parts["loss_confidence"] = float(conf_loss.detach().item())
    parts["loss_total"] = float(total.detach().item())
    return total, parts


def train_step(model: FIMModel, optimizer: torch.optim.Optimizer,
               batch: dict[str, torch.Tensor], device: torch.device,
               label_smoothing: float = 0.05) -> dict[str, float]:
    model.train()
    frame = batch["frame"].to(device)
    temporal = batch["temporal"].to(device)
    ax = batch["ax"].to(device)
    targets = {t: batch[t].to(device) for t in TASKS}
    out = model(frame, temporal, ax)
    loss, parts = compute_loss(out, targets, label_smoothing=label_smoothing)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return parts


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((preds == c) & (targets == c)))
        fp = int(np.sum((preds == c) & (targets != c)))
        fn = int(np.sum((preds != c) & (targets == c)))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


@torch.no_grad()
def evaluate(model: FIMModel, loader: DataLoader, device: torch.device,
             criterion: bool = True) -> dict[str, Any]:
    model.eval()
    all_preds = {t: [] for t in TASKS}
    all_targets = {t: [] for t in TASKS}
    confs: list[np.ndarray] = []
    all_correct: list[np.ndarray] = []
    losses: list[float] = []
    for batch in loader:
        frame = batch["frame"].to(device)
        temporal = batch["temporal"].to(device)
        ax = batch["ax"].to(device)
        out = model(frame, temporal, ax)
        targets = {t: batch[t].to(device) for t in TASKS}
        if criterion:
            _, parts = compute_loss(out, targets)
            losses.append(parts["loss_total"])
        for t in TASKS:
            all_preds[t].append(out[t].argmax(-1).cpu().numpy())
            all_targets[t].append(targets[t].cpu().numpy())
        preds = {t: out[t].argmax(-1) for t in TASKS}
        p = torch.softmax(out["intent"], dim=-1).max(-1).values
        c = torch.sigmoid(out["confidence_logit"]).squeeze(-1)
        confs.append((0.5 * c + 0.5 * p).cpu().numpy())
        all_correct.append(torch.stack([preds[t].eq(targets[t]) for t in TASKS], dim=1).all(1).cpu().numpy())
    metrics: dict[str, Any] = {}
    for t in TASKS:
        preds = np.concatenate(all_preds[t])
        tgts = np.concatenate(all_targets[t])
        metrics[f"{t}_acc"] = float(np.mean(preds == tgts)) if len(tgts) else 0.0
        metrics[f"{t}_macro_f1"] = macro_f1(preds, tgts, NUM_CLASSES[t])
    if losses:
        metrics["val_loss"] = float(np.mean(losses))
    if confs:
        conf = np.concatenate(confs)
        corr = np.concatenate(all_correct).astype(np.float32)
        metrics["confidence_mean"] = float(conf.mean())
        metrics["joint_acc"] = float(corr.mean())
        metrics["ece"] = float(expected_calibration_error(conf, corr))
    return metrics


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


def build_loaders(data_dir: str | Path | list[str | Path], batch_size: int, seed: int,
                  max_train: int | None = None, max_val: int | None = None,
                  augment: bool = False, augment_seed: int = 0
                  ) -> tuple[DataLoader, DataLoader]:
    dirs = [d.strip() for d in str(data_dir).split(",") if d.strip()] if not isinstance(data_dir, list) else data_dir
    train_sets = [FIMDataset(d, "train", max_samples=max_train, augment=augment,
                             augment_seed=augment_seed) for d in dirs]
    val_sets = [FIMDataset(d, "val", max_samples=max_val) for d in dirs]
    train_ds = train_sets[0] if len(train_sets) == 1 else torch.utils.data.ConcatDataset(train_sets)
    val_ds = val_sets[0] if len(val_sets) == 1 else torch.utils.data.ConcatDataset(val_sets)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, generator=g, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    if "," not in str(args.data_dir) and not (data_dir / "labels.jsonl").exists():
        print(f"[data] {data_dir} missing, generating synthetic dataset "
              f"(train={args.n_train}, val={args.n_val}, seed={args.data_seed}, "
              f"chinese={args.chinese})")
        generate_dataset(data_dir, args.n_train, args.n_val, seed=args.data_seed,
                         chinese=args.chinese, overwrite=True)
    if "," not in str(args.data_dir) and not (data_dir / "labels.jsonl").exists():
        raise FileNotFoundError(f"no labels.jsonl in {data_dir}")

    data_dirs = [Path(d.strip()) for d in str(args.data_dir).split(",") if d.strip()]
    for d in data_dirs:
        if not (d / "labels.jsonl").exists():
            raise FileNotFoundError(f"no labels.jsonl in {d}")
    records = [r for d in data_dirs for r in load_records(d)]
    print(f"[data] {args.data_dir}: {len(records)} samples "
          f"(train={sum(r['split']=='train' for r in records)}, "
          f"val={sum(r['split']=='val' for r in records)})")

    device = select_device(args.device)
    train_loader, val_loader = build_loaders(
        args.data_dir, args.batch_size, args.seed, args.max_train, args.max_val,
        augment=args.augment, augment_seed=args.seed + 1234)
    model = FIMModel().to(device)
    n_params = count_parameters(model)
    print(f"[model] FIM params={n_params:,} device={device}")

    # EMA（指数滑动平均）：更稳、更抗过拟合，权重烘焙校准更好
    ema_decay = float(getattr(args, "ema_decay", 0.995) or 0.0)
    ema_model: FIMModel | None = None
    if ema_decay > 0.0:
        ema_model = FIMModel().to(device)
        ema_model.load_state_dict(model.state_dict())
        for p_ in ema_model.parameters():
            p_.requires_grad_(False)
        ema_model.eval()
    ema_steps = 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    out_path = Path(args.out)
    metrics_path = Path(args.metrics)
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_epoch = -1
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss_sums: dict[str, float] = {}
        n_batches = 0
        for batch in train_loader:
            parts = train_step(model, optimizer, batch, device,
                               label_smoothing=float(getattr(args, "label_smoothing", 0.05)))
            for k, v in parts.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v
            n_batches += 1
            if ema_model is not None:
                ema_steps += 1
                decay = min(ema_decay, (1.0 + ema_steps) / (10.0 + ema_steps))
                with torch.no_grad():
                    for pe, p_ in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(decay).add_(p_, alpha=1.0 - decay)
                    for be, b_ in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(b_)
        scheduler.step()
        train_metrics = {k: v / max(n_batches, 1) for k, v in loss_sums.items()}
        eval_model = ema_model if ema_model is not None else model
        val_metrics = evaluate(eval_model, val_loader, device)
        if ema_model is not None:
            raw_val = evaluate(model, val_loader, device)
            train_metrics["raw_joint_acc"] = raw_val.get("joint_acc", 0.0)
            train_metrics["raw_loss_total"] = raw_val.get("val_loss", 0.0)
        epoch_time = time.time() - t0
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics,
               "seconds": round(epoch_time, 2), "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        score = 0.5 * (val_metrics["intent_acc"] + val_metrics["change_type_acc"]
                       + val_metrics["component_acc"])
        print(f"[epoch {epoch}/{args.epochs}] loss={train_metrics['loss_total']:.4f} "
              f"val change={val_metrics['change_type_acc']:.3f} "
              f"comp={val_metrics['component_acc']:.3f} "
              f"intent={val_metrics['intent_acc']:.3f} "
              f"intent_f1={val_metrics['intent_macro_f1']:.3f} "
              f"({epoch_time:.1f}s)")
        if score >= best_score:
            best_score = score
            best_metrics = val_metrics
            best_epoch = epoch
            save_checkpoint(out_path, eval_model, {
                "epoch": epoch,
                "metrics": val_metrics,
                "args": vars(args),
                "params": n_params,
                "ema": ema_model is not None,
                "arch": "fim_v2_res_se_motion",
            })

    total_time = time.time() - t_start
    report = {
        "args": vars(args),
        "params": n_params,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val": best_metrics,
        "history": history,
        "elapsed_seconds": round(total_time, 2),
        "checkpoint": str(out_path),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] best epoch={best_epoch} intent_acc={best_metrics.get('intent_acc', 0):.3f} "
          f"elapsed={total_time:.1f}s ckpt={out_path} metrics={metrics_path}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FIM on synthetic/real UI frame data")
    p.add_argument("--data-dir", default=str(TRAINING_DIR / "data" / "synth"))
    p.add_argument("--n-train", type=int, default=800, help="synth samples if data missing")
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--chinese", action="store_true")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay (0 disables)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                   help="apply real-screen augmentations to training frames (default: on)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--out", default=str(TRAINING_DIR / "checkpoints" / "fim.pt"))
    p.add_argument("--metrics", default=str(TRAINING_DIR / "metrics.json"))
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
