"""Small-scale training entry for the FIM Predictor 1.0 prototype.

IMPORTANT: the default datasets are synthetic future-prediction data
(``training/data/predictor_mix_en|zh``, source=synthetic). Results are
synthetic-baseline numbers, NOT real-world accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.future_dataset import FUTURE_SIZE, FutureDataset  # noqa: E402
from predictor.model import (  # noqa: E402
    ARCH, NUM_CHANGE, NUM_COMPONENT, NUM_INTENT, PredictorModel,
    count_parameters, save_checkpoint,
)
from synth import CHANGE_TYPES, COMPONENTS, INTENTS  # noqa: E402


def macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = float(np.sum((preds == c) & (targets == c)))
        fp = float(np.sum((preds == c) & (targets != c)))
        fn = float(np.sum((preds != c) & (targets == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(conf) == 0:
        return 0.0
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not np.any(mask):
            continue
        ece += float(np.mean(mask)) * abs(float(np.mean(conf[mask])) - float(np.mean(correct[mask])))
    return float(ece)


def compute_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    state = F.mse_loss(out["future_state"], batch["future_state"])
    ce_change = F.cross_entropy(out["change_type"], batch["change_type"])
    ce_comp = F.cross_entropy(out["component"], batch["component"])
    ce_intent = F.cross_entropy(out["intent"], batch["intent"])
    time_loss = F.smooth_l1_loss(out["time"], batch["time"])
    with torch.no_grad():
        joint = (
            (out["change_type"].argmax(1) == batch["change_type"])
            & (out["component"].argmax(1) == batch["component"])
            & (out["intent"].argmax(1) == batch["intent"])
        ).float()
    conf_loss = F.binary_cross_entropy_with_logits(
        out["confidence_logit"].squeeze(-1), joint)
    total = state + ce_change + ce_comp + ce_intent + 0.2 * time_loss + 0.3 * conf_loss
    return total, {
        "state_mse": float(state.item()),
        "ce_change": float(ce_change.item()),
        "ce_component": float(ce_comp.item()),
        "ce_intent": float(ce_intent.item()),
        "time_loss": float(time_loss.item()),
        "conf_loss": float(conf_loss.item()),
        "total": float(total.item()),
    }


def train_epoch(model: PredictorModel, loader: DataLoader, optimizer: torch.optim.Optimizer,
                device: torch.device) -> dict[str, float]:
    model.train()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["temporal"], batch["dt"])
        loss, parts = compute_loss(out, batch)
        loss.backward()
        optimizer.step()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def _eval_with_targets(model: PredictorModel, loader: DataLoader, device: torch.device
                       ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate model and persistence baseline (clean implementation)."""
    model.eval()
    base_cls = {
        "change_type": CHANGE_TYPES.index("none"),
        "component": COMPONENTS.index("unknown"),
        "intent": INTENTS.index("idle"),
    }
    p_all = {k: [] for k in base_cls}
    t_all = {k: [] for k in base_cls}
    confs, joints = [], []
    state_sum = base_state_sum = time_sum = base_time_sum = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            out = model.predict(batch["temporal"], batch["dt"])
            bs = batch["temporal"].shape[0]
            n += bs
            state_sum += float(F.mse_loss(out["future_state"], batch["future_state"],
                                          reduction="sum").item())
            time_sum += float(torch.abs(out["time"] - batch["time"]).sum().item())
            for k in base_cls:
                p_all[k].append(out[k].cpu().numpy())
                t_all[k].append(batch[k].cpu().numpy())
            confs.append(out["confidence"].cpu().numpy())
            joint = ((out["change_type"] == batch["change_type"])
                     & (out["component"] == batch["component"])
                     & (out["intent"] == batch["intent"]))
            joints.append(joint.cpu().numpy())

            last = batch["temporal"][:, -1:, :, :]
            last_up = F.interpolate(last, size=(FUTURE_SIZE, FUTURE_SIZE),
                                    mode="bilinear", align_corners=False)
            base_state_sum += float(F.mse_loss(last_up, batch["future_state"],
                                                reduction="sum").item())
            base_time_sum += float(torch.abs(torch.ones_like(batch["time"]) - batch["time"]).sum().item())

    m: dict[str, Any] = {"n_samples": n}
    for k, num in (("change_type", NUM_CHANGE), ("component", NUM_COMPONENT),
                   ("intent", NUM_INTENT)):
        p = np.concatenate(p_all[k])
        t = np.concatenate(t_all[k])
        m[f"{k}_acc"] = float(np.mean(p == t))
        m[f"{k}_macro_f1"] = macro_f1(p, t, num)
    joint_arr = np.concatenate(joints)
    m["joint_acc"] = float(np.mean(joint_arr))
    m["state_mse"] = state_sum / max(n * FUTURE_SIZE * FUTURE_SIZE, 1)
    m["time_mae"] = time_sum / max(n, 1)
    conf = np.concatenate(confs)
    m["confidence_mean"] = float(np.mean(conf))
    m["ece"] = expected_calibration_error(conf, joint_arr.astype(np.float32))

    b: dict[str, Any] = {
        "state_mse": base_state_sum / max(n * FUTURE_SIZE * FUTURE_SIZE, 1),
        "time_mae": base_time_sum / max(n, 1),
    }
    base_joint = np.ones(n, dtype=bool)
    for k, num in (("change_type", NUM_CHANGE), ("component", NUM_COMPONENT),
                   ("intent", NUM_INTENT)):
        t = np.concatenate(t_all[k])
        bp = np.full_like(t, base_cls[k])
        b[f"{k}_acc"] = float(np.mean(bp == t))
        b[f"{k}_macro_f1"] = macro_f1(bp, t, num)
        base_joint &= (bp == t)
    b["joint_acc"] = float(np.mean(base_joint))
    return m, b


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def bench_cpu(model: PredictorModel, iters: int = 80) -> dict[str, float]:
    model = model.cpu().eval()
    x = torch.randn(1, 8, 64, 64)
    dt = torch.ones(1, 1)
    with torch.no_grad():
        for _ in range(10):
            model(x, dt)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x, dt)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "iters": iters,
    }


def export_onnx(model: PredictorModel, out_path: Path) -> dict[str, Any]:
    class Wrapper(nn.Module):
        def __init__(self, m: PredictorModel):
            super().__init__()
            self.m = m

        def forward(self, temporal: torch.Tensor, dt: torch.Tensor):
            o = self.m(temporal, dt)
            return (o["future_state"], o["change_type"], o["component"],
                    o["intent"], o["time"], o["confidence_logit"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = Wrapper(model.cpu().eval()).eval()
    example = (torch.randn(1, 8, 64, 64), torch.ones(1, 1))
    torch.onnx.export(
        wrapper, example, str(out_path),
        input_names=["temporal", "dt"],
        output_names=["future_state", "change_type", "component", "intent", "time", "confidence_logit"],
        dynamic_axes={
            "temporal": {0: "batch"}, "dt": {0: "batch"}, "future_state": {0: "batch"},
            "change_type": {0: "batch"}, "component": {0: "batch"}, "intent": {0: "batch"},
            "time": {0: "batch"}, "confidence_logit": {0: "batch"},
        },
        opset_version=17, dynamo=False,
    )
    return {"path": str(out_path), "size_bytes": out_path.stat().st_size}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FIM Predictor 1.0 prototype (synthetic baseline)")
    default_dirs = ",".join([
        str(TRAINING_DIR / "data" / "predictor_mix_en"),
        str(TRAINING_DIR / "data" / "predictor_mix_zh"),
    ])
    p.add_argument("--data-dir", default=default_dirs)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--out", default=str(TRAINING_DIR / "outputs" / "predictor" / "fim_predictor_1.0_proto.pt"))
    p.add_argument("--metrics", default=str(TRAINING_DIR / "outputs" / "predictor" / "metrics.json"))
    p.add_argument("--no-onnx", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dirs = [Path(d.strip()) for d in args.data_dir.split(",") if d.strip()]
    train_ds = FutureDataset(dirs, split="train", max_samples=args.max_train)
    val_ds = FutureDataset(dirs, split="val", max_samples=args.max_val)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} dirs={[str(d) for d in dirs]}")
    device = torch.device("mps") if (args.device in ("auto", "mps") and torch.backends.mps.is_available()) else torch.device("cpu")
    if args.device == "cpu":
        device = torch.device("cpu")
    print(f"[device] {device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = PredictorModel().to(device)
    n_params = count_parameters(model)
    print(f"[model] {ARCH} params={n_params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_score = -1e9
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_baseline: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    t0 = time.time()
    out_path = Path(args.out)
    for epoch in range(1, args.epochs + 1):
        te = time.time()
        tr = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        val, base = _eval_with_targets(model, val_loader, device)
        avg_acc = (val["change_type_acc"] + val["component_acc"] + val["intent_acc"]) / 3.0
        score = avg_acc - 0.5 * val["state_mse"]
        history.append({"epoch": epoch, "train": tr, "val": val, "seconds": round(time.time() - te, 1)})
        print(f"[epoch {epoch}/{args.epochs}] loss={tr['total']:.4f} "
              f"state_mse={val['state_mse']:.4f} change={val['change_type_acc']:.3f} "
              f"comp={val['component_acc']:.3f} intent={val['intent_acc']:.3f} "
              f"joint={val['joint_acc']:.3f} time_mae={val['time_mae']:.3f} "
              f"({time.time() - te:.1f}s)")
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = val
            best_baseline = base
            save_checkpoint(out_path, model, {
                "epoch": epoch,
                "metrics": val,
                "baseline": base,
                "args": vars(args),
                "params": n_params,
                "arch": ARCH,
                "source": "synthetic",
            })
    total_time = round(time.time() - t0, 1)

    cpu_bench = bench_cpu(model)
    onnx_info: dict[str, Any] = {}
    if not args.no_onnx:
        try:
            onnx_path = out_path.parent / (out_path.stem + ".onnx")
            onnx_info = export_onnx(model, onnx_path)
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(onnx_info["path"], providers=["CPUExecutionProvider"])
                x = torch.randn(1, 8, 64, 64).numpy()
                dt = np.ones((1, 1), dtype=np.float32)
                feeds = {"temporal": x, "dt": dt}
                for _ in range(10):
                    sess.run(None, feeds)
                times = []
                for _ in range(80):
                    t1 = time.perf_counter()
                    sess.run(None, feeds)
                    times.append((time.perf_counter() - t1) * 1000.0)
                arr = np.asarray(times)
                onnx_info.update({
                    "median_ms": round(float(np.median(arr)), 3),
                    "p95_ms": round(float(np.percentile(arr, 95)), 3),
                    "runtime": f"onnxruntime {ort.__version__}",
                })
            except Exception as exc:  # pragma: no cover
                onnx_info["runtime_error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # pragma: no cover
            onnx_info = {"error": f"{type(exc).__name__}: {exc}"}

    report = {
        "arch": ARCH,
        "source_note": "synthetic baseline only; NOT real-world accuracy",
        "args": vars(args),
        "params": n_params,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val": best_metrics,
        "persistence_baseline": best_baseline,
        "history": history,
        "elapsed_seconds": total_time,
        "cpu_bench": cpu_bench,
        "onnx": onnx_info,
        "checkpoint": str(out_path),
    }
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] best_epoch={best_epoch} joint_acc={best_metrics.get('joint_acc', 0):.3f} "
          f"state_mse={best_metrics.get('state_mse', 0):.4f} elapsed={total_time}s")
    print(f"[baseline] persistence state_mse={best_baseline.get('state_mse', 0):.4f} "
          f"joint_acc={best_baseline.get('joint_acc', 0):.3f}")
    print(f"[output] ckpt={out_path} metrics={metrics_path} onnx={onnx_info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())