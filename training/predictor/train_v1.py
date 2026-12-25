"""阶段五：FIM Predictor 1.0（方案 B：结构化 GRU）CPU 训练/验证/断点续训/ONNX 导出。

严格数据来源声明：默认数据目录 `training/data/predictor_mix_en|zh` 全部是
`source=synthetic, label_source=synthetic` 的未来预测合成数据；本脚本产出的指标仅为
synthetic baseline，禁止当作真实世界准确率。真实弱标注数据当前仅 1 条（阶段三冒烟），
会在 metrics 中单独标注可用样本数，不混入训练结论。

用法：
  cd training && .venv/bin/python predictor/train_v1.py \
      --run-dir outputs/predictor/v1_phase5_en \
      --train-dirs data/predictor_mix_en --val-dirs data/predictor_mix_en \
      --epochs 8 --batch-size 64 --seed 42 --patience 3
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predictor.dataset_v1 import PredictorV1Dataset  # noqa: E402
from predictor.model_v1 import (  # noqa: E402
    DEFAULT_UNCERTAINTY_THRESHOLD,
    NUM_CHANGE,
    NUM_COMPONENT,
    NUM_INTENT,
    StructuredFIMPredictor,
    build_predictor,
    compute_uncertainty,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from predictor.onnx_v1 import (  # noqa: E402
    export_onnx,
    torch_latency_ms,
    verify_and_benchmark_onnx,
)

STATE_NS = ["changed_ratio", "mean_abs_diff", "bright_ratio", "dark_ratio",
            "brightness_delta", "contrast_delta", "layout_shift", "center_change"]


# ----------------------------------------------------------------------------- metrics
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


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    if len(conf) == 0:
        return 0.0
    ece = 0.0
    correct_f = correct.astype(np.float32)
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not np.any(mask):
            continue
        ece += float(np.mean(mask)) * abs(float(np.mean(conf[mask])) - float(np.mean(correct_f[mask])))
    return float(ece)


def _core_metrics(
    state_pred: np.ndarray,
    state_target: np.ndarray,
    change_pred: np.ndarray,
    change_target: np.ndarray,
    comp_pred: np.ndarray,
    comp_target: np.ndarray,
    intent_pred: np.ndarray,
    intent_target: np.ndarray,
    time_pred: np.ndarray,
    time_target: np.ndarray,
    *,
    state_tol: float = 0.15,
) -> dict[str, float]:
    err = state_pred - state_target
    state_acc = float(np.mean(np.abs(err) <= state_tol))
    joint = (
        (change_pred == change_target)
        & (comp_pred == comp_target)
        & (intent_pred == intent_target)
    )
    out: dict[str, float] = {
        "n_samples": int(len(change_target)),
        "state_mse": round(float(np.mean(err ** 2)), 6),
        "state_mae": round(float(np.mean(np.abs(err))), 6),
        f"state_acc_tol_{state_tol:.2f}": round(state_acc, 6),
        "change_type_acc": round(float(np.mean(change_pred == change_target)), 6),
        "change_type_macro_f1": round(macro_f1(change_pred, change_target, NUM_CHANGE), 6),
        "component_acc": round(float(np.mean(comp_pred == comp_target)), 6),
        "component_macro_f1": round(macro_f1(comp_pred, comp_target, NUM_COMPONENT), 6),
        "intent_acc": round(float(np.mean(intent_pred == intent_target)), 6),
        "intent_macro_f1": round(macro_f1(intent_pred, intent_target, NUM_INTENT), 6),
        "joint_acc": round(float(np.mean(joint)), 6),
        "time_mae": round(float(np.mean(np.abs(time_pred - time_target))), 6),
        "time_rmse": round(float(np.sqrt(np.mean((time_pred - time_target) ** 2))), 6),
    }
    return out


def _loss_terms(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    state_weight: float = 2.0,
    time_weight: float = 1.0,
    time_changed_only: bool = False,
    sigma_nll_weight: float = 0.2,
    conf_weight: float = 0.5,
    label_smoothing: float = 0.0,
) -> dict[str, torch.Tensor]:
    ce_change = F.cross_entropy(
        out["change_type"], batch["change_type"], label_smoothing=label_smoothing
    )
    ce_comp = F.cross_entropy(
        out["component"], batch["component"], label_smoothing=label_smoothing
    )
    ce_intent = F.cross_entropy(
        out["intent"], batch["intent"], label_smoothing=label_smoothing
    )
    state_loss = F.mse_loss(out["future_state"], batch["future_state"])
    sigma = out["time_sigma"].clamp_min(0.02)
    time_err = (batch["time"] - out["time"])
    nll_terms = 0.5 * (time_err / sigma) ** 2 + torch.log(sigma)
    if time_changed_only:
        changed_mask = batch["change_type"] != 0
        if bool(changed_mask.any()):
            time_loss = F.smooth_l1_loss(out["time"][changed_mask], batch["time"][changed_mask])
            nll = nll_terms[changed_mask].mean()
        else:
            time_loss = out["time"].sum() * 0.0
            nll = out["time_sigma"].sum() * 0.0
    else:
        time_loss = F.smooth_l1_loss(out["time"], batch["time"])
        nll = nll_terms.mean()
    joint_correct = (
        (out["change_type"].argmax(dim=-1) == batch["change_type"])
        & (out["component"].argmax(dim=-1) == batch["component"])
        & (out["intent"].argmax(dim=-1) == batch["intent"])
    ).float()
    conf_loss = F.binary_cross_entropy_with_logits(out["confidence_logit"], joint_correct)
    total = (
        ce_change + ce_comp + ce_intent
        + state_weight * state_loss
        + time_weight * time_loss
        + sigma_nll_weight * nll
        + conf_weight * conf_loss
    )
    return {
        "total": total, "change": ce_change, "component": ce_comp, "intent": ce_intent,
        "state": state_loss, "time": time_loss, "sigma_nll": nll, "confidence": conf_loss,
    }


def _accumulate_arrays(
    state_pred: np.ndarray, state_target: np.ndarray,
    change_prob: np.ndarray, change_target: np.ndarray,
    comp_prob: np.ndarray, comp_target: np.ndarray,
    intent_prob: np.ndarray, intent_target: np.ndarray,
    time_pred: np.ndarray, time_target: np.ndarray,
    conf_joint: np.ndarray, conf_change: np.ndarray,
    unc_score: np.ndarray, unc_flag: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "state_pred": state_pred, "state_target": state_target,
        "change_prob": change_prob, "change_target": change_target,
        "comp_prob": comp_prob, "comp_target": comp_target,
        "intent_prob": intent_prob, "intent_target": intent_target,
        "time_pred": time_pred, "time_target": time_target,
        "conf_joint": conf_joint, "conf_change": conf_change,
        "unc_score": unc_score, "unc_flag": unc_flag,
    }


@torch.no_grad()
def evaluate(model: StructuredFIMPredictor, loader: DataLoader,
             *, uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
             time_weight: float = 1.0,
             time_changed_only: bool = False,
             label_smoothing: float = 0.0) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    collected: dict[str, list[np.ndarray]] = {
        k: [] for k in (
            "state_pred", "state_target", "change_prob", "change_target",
            "comp_prob", "comp_target", "intent_prob", "intent_target",
            "time_pred", "time_target", "conf_joint", "conf_change",
            "unc_score", "unc_flag",
        )
    }
    for batch in loader:
        out = model(batch["history"], dt=batch["dt"], ui_state=batch["ui_state"])
        terms = _loss_terms(
            out, batch, time_weight=time_weight, time_changed_only=time_changed_only,
            label_smoothing=label_smoothing,
        )
        b = int(batch["history"].shape[0])
        total_loss += float(terms["total"]) * b
        total_n += b

        p_change = torch.softmax(out["change_type"], dim=-1)
        p_comp = torch.softmax(out["component"], dim=-1)
        p_intent = torch.softmax(out["intent"], dim=-1)
        un = compute_uncertainty(
            out["change_type"], out["component"], out["intent"],
            out["time"], out["time_sigma"], out["confidence_logit"],
            threshold=uncertainty_threshold,
        )
        change_pred = p_change.argmax(dim=-1)
        comp_pred = p_comp.argmax(dim=-1)
        intent_pred = p_intent.argmax(dim=-1)
        joint_ok = (
            (change_pred == batch["change_type"])
            & (comp_pred == batch["component"])
            & (intent_pred == batch["intent"])
        ).float()
        collected["state_pred"].append(out["future_state"].cpu().numpy())
        collected["state_target"].append(batch["future_state"].cpu().numpy())
        collected["change_prob"].append(p_change.cpu().numpy())
        collected["change_target"].append(batch["change_type"].cpu().numpy())
        collected["comp_prob"].append(p_comp.cpu().numpy())
        collected["comp_target"].append(batch["component"].cpu().numpy())
        collected["intent_prob"].append(p_intent.cpu().numpy())
        collected["intent_target"].append(batch["intent"].cpu().numpy())
        collected["time_pred"].append(out["time"].cpu().numpy())
        collected["time_target"].append(batch["time"].cpu().numpy())
        collected["conf_joint"].append(un["confidence"].cpu().numpy())
        collected["conf_change"].append(p_change.max(dim=-1).values.cpu().numpy())
        collected["unc_score"].append(un["uncertainty_score"].cpu().numpy())
        collected["unc_flag"].append(un["uncertainty_flag"].cpu().numpy())

    arr = {k: np.concatenate(v, axis=0) for k, v in collected.items()}
    state_pred = arr["state_pred"]
    state_target = arr["state_target"]
    change_pred = arr["change_prob"].argmax(axis=-1)
    comp_pred = arr["comp_prob"].argmax(axis=-1)
    intent_pred = arr["intent_prob"].argmax(axis=-1)
    metrics = _core_metrics(
        state_pred, state_target,
        change_pred, arr["change_target"].reshape(-1),
        comp_pred, arr["comp_target"].reshape(-1),
        intent_pred, arr["intent_target"].reshape(-1),
        arr["time_pred"], arr["time_target"].reshape(-1),
    )
    joint_ok = (
        (change_pred == arr["change_target"].reshape(-1))
        & (comp_pred == arr["comp_target"].reshape(-1))
        & (intent_pred == arr["intent_target"].reshape(-1))
    )
    flag = arr["unc_flag"].astype(bool)
    time_changed_mask = arr["change_target"].reshape(-1) != 0
    time_mae_changed = (
        float(np.mean(np.abs(
            arr["time_pred"].reshape(-1)[time_changed_mask]
            - arr["time_target"].reshape(-1)[time_changed_mask]
        )))
        if np.any(time_changed_mask) else 0.0
    )
    metrics.update({
        "val_loss": round(total_loss / max(1, total_n), 6),
        "time_mae_changed": round(time_mae_changed, 6),
        "ece_change_type": round(expected_calibration_error(
            arr["conf_change"].reshape(-1), change_pred == arr["change_target"].reshape(-1)
        ), 6),
        "ece_joint_confidence": round(expected_calibration_error(
            arr["conf_joint"].reshape(-1), joint_ok
        ), 6),
        "mean_confidence": round(float(np.mean(arr["conf_joint"])), 6),
        "mean_uncertainty_score": round(float(np.mean(arr["unc_score"])), 6),
        "uncertainty_flag_rate": round(float(np.mean(flag)), 6),
        "change_acc_unflagged": round(float(np.mean(
            (change_pred == arr["change_target"].reshape(-1))[~flag]
        )) if np.any(~flag) else 0.0, 6),
        "change_acc_flagged": round(float(np.mean(
            (change_pred == arr["change_target"].reshape(-1))[flag]
        )) if np.any(flag) else 0.0, 6),
    })
    return metrics


@torch.no_grad()
def persistence_baseline(loader: DataLoader) -> dict[str, float]:
    """预测“下一秒界面不变”：change=none(0), component=unknown(8), intent=idle(0),
    time=1.0, state=[0,0,0,0,0.5,0.5,0,0]。"""
    states, change_t, comp_t, intent_t, time_t = [], [], [], [], []
    for batch in loader:
        states.append(batch["future_state"].numpy())
        change_t.append(batch["change_type"].numpy())
        comp_t.append(batch["component"].numpy())
        intent_t.append(batch["intent"].numpy())
        time_t.append(batch["time"].numpy())
    state_target = np.concatenate(states, axis=0)
    n = state_target.shape[0]
    state_pred = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0], dtype=np.float32), (n, 1))
    change_t = np.concatenate(change_t)
    comp_t = np.concatenate(comp_t)
    intent_t = np.concatenate(intent_t)
    time_t = np.concatenate(time_t)
    return _core_metrics(
        state_pred, state_target,
        np.zeros(n, dtype=np.int64), change_t,
        np.full(n, 8, dtype=np.int64), comp_t,
        np.zeros(n, dtype=np.int64), intent_t,
        np.ones(n, dtype=np.float32), time_t,
    )


# ----------------------------------------------------------------------------- training
def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def _dep_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version(), "torch": torch.__version__}
    for name in ("numpy", "pillow", "onnx", "onnxruntime"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _save_last(path: Path, model: StructuredFIMPredictor,
               optimizer: torch.optim.Optimizer, scheduler: Any,
               *, next_epoch: int, best_val_loss: float, best_epoch: int, wait: int,
               best_score: float | None = None,
               best_score_metric: str = "val_loss") -> None:
    payload = {
        "state_dict": model.state_dict(),
        "arch": model.arch,
        "model_config": {
            "ui_dim": model.ui_dim, "hidden": model.hidden,
            "context_dim": model.context_dim, "dropout": model.dropout_rate,
        },
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "next_epoch": int(next_epoch),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "wait": int(wait),
        "best_score": float(best_val_loss if best_score is None else best_score),
        "best_score_metric": str(best_score_metric),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_last(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "optimizer" not in payload:
        raise ValueError(
            f"resume checkpoint must be a train_v1 last checkpoint (missing optimizer): {path}"
        )
    return payload


def run_training(
    *,
    run_dir: str | Path,
    train_dirs: list[str | Path],
    val_dirs: list[str | Path],
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    patience: int = 3,
    min_delta: float = 1e-4,
    threads: int = 2,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    resume: str | Path | None = None,
    onnx_iters: int = 100,
    latency_iters: int = 100,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    export_onnx_flag: bool = True,
    variant: str = "structured",
    time_weight: float = 1.0,
    time_changed_only: bool = False,
    checkpoint_metric: str = "val_loss",
    dropout: float | None = None,
    label_smoothing: float = 0.0,
    input_noise: float = 0.0,
) -> dict[str, Any]:
    if checkpoint_metric not in ("val_loss", "time_mae_changed"):
        raise ValueError(
            f"unsupported checkpoint_metric {checkpoint_metric!r}; "
            "expected 'val_loss' or 'time_mae_changed'"
        )
    if dropout is not None and not (0.0 <= float(dropout) < 1.0):
        raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
    if not (0.0 <= float(label_smoothing) < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing!r}")
    if float(input_noise) < 0.0:
        raise ValueError(f"input_noise must be >= 0, got {input_noise!r}")
    run = Path(run_dir).resolve()
    best_path = run / "fim_predictor_v1_best.pt"
    last_path = run / "fim_predictor_v1_last.pt"
    onnx_path = run / "fim_predictor_v1.onnx"
    metrics_path = run / "metrics.json"
    log_path = run / "train_log.jsonl"
    if resume is None and run.exists() and any(run.iterdir()):
        raise FileExistsError(
            f"run_dir is not empty: {run}; choose a new run_dir or pass --resume <last.pt>"
        )
    run.mkdir(parents=True, exist_ok=True)

    _seed_everything(seed)
    torch.set_num_threads(int(threads))

    train_ds = PredictorV1Dataset(
        train_dirs, split="train", max_samples=max_train_samples
    )
    val_ds = PredictorV1Dataset(val_dirs, split="val", max_samples=max_val_samples)
    train_sources = train_ds.source_summary()
    val_sources = val_ds.source_summary()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model_kwargs: dict[str, Any] = {}
    if dropout is not None:
        model_kwargs["dropout"] = float(dropout)
    model = build_predictor(variant, **model_kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05
    )
    start_epoch = 0
    best_val_loss = float("inf")
    best_score = float("inf")
    best_score_metric = checkpoint_metric
    best_epoch = -1
    wait = 0
    if resume is not None:
        payload = _load_last(Path(resume))
        model.load_state_dict(payload["state_dict"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = int(payload.get("next_epoch", 0))
        saved_metric = str(payload.get("best_score_metric", "val_loss"))
        if saved_metric == checkpoint_metric:
            best_val_loss = float(payload.get("best_val_loss", float("inf")))
            best_score = float(payload.get("best_score", best_val_loss))
            best_epoch = int(payload.get("best_epoch", -1))
            wait = int(payload.get("wait", 0))

    config = {
        "variant": variant,
        "train_dirs": [str(Path(d).resolve()) for d in train_dirs],
        "val_dirs": [str(Path(d).resolve()) for d in val_dirs],
        "epochs": int(epochs), "start_epoch": int(start_epoch),
        "batch_size": int(batch_size), "lr": float(lr),
        "weight_decay": float(weight_decay), "seed": int(seed),
        "patience": int(patience), "min_delta": float(min_delta),
        "threads": int(threads), "max_train_samples": max_train_samples,
        "max_val_samples": max_val_samples, "resume": str(resume) if resume else None,
        "uncertainty_threshold": float(uncertainty_threshold),
        "time_weight": float(time_weight),
        "time_changed_only": bool(time_changed_only),
        "checkpoint_metric": checkpoint_metric,
        "dropout": float(model.dropout_rate),
        "label_smoothing": float(label_smoothing),
        "input_noise": float(input_noise),
    }
    notes = [
        "ALL training/validation samples in this run are declared by their labels.jsonl "
        "source/label_source fields; see data.train_sources / data.val_sources.",
        "Synthetic or weak_label results are NOT real-world human-annotated accuracy.",
    ]
    history: list[dict[str, Any]] = []
    if resume is not None and log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                history.append(json.loads(line))

    early_stopped = False
    for epoch in range(start_epoch, int(epochs)):
        t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        epoch_gen = torch.Generator().manual_seed(int(seed) * 100003 + int(epoch))
        for batch in train_loader:
            optimizer.zero_grad()
            model_history = batch["history"]
            if float(input_noise) > 0.0:
                noise = torch.randn(
                    model_history.shape, generator=epoch_gen, dtype=model_history.dtype
                )
                model_history = (model_history + noise * float(input_noise)).clamp(-1.0, 1.0)
            out = model(model_history, dt=batch["dt"], ui_state=batch["ui_state"])
            terms = _loss_terms(
                out, batch, time_weight=time_weight, time_changed_only=time_changed_only,
                label_smoothing=label_smoothing,
            )
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            b = int(batch["history"].shape[0])
            train_loss_sum += float(terms["total"].detach()) * b
            train_n += b
        lr_used = float(optimizer.param_groups[0]["lr"])
        val_metrics = evaluate(
            model, val_loader, uncertainty_threshold=uncertainty_threshold,
            time_weight=time_weight, time_changed_only=time_changed_only,
            label_smoothing=label_smoothing,
        )
        scheduler.step()
        val_loss = float(val_metrics["val_loss"])
        score = (
            val_loss if checkpoint_metric == "val_loss"
            else float(val_metrics["time_mae_changed"])
        )
        improved = score < (best_score - min_delta)
        if improved:
            best_val_loss = val_loss
            best_score = score
            best_epoch = epoch
            wait = 0
            save_checkpoint(
                best_path, model,
                meta={
                    "phase": "5",
                    "data_source": "see data.train_sources/val_sources in metrics.json",
                    "synthetic_only": all(k.startswith("source=synthetic|") for k in train_sources),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "best_score": score,
                    "best_score_metric": checkpoint_metric,
                    "val_metrics": val_metrics,
                    "config": config,
                },
                overwrite=best_path.exists(),
            )
        else:
            wait += 1
        elapsed = time.perf_counter() - t0
        log_row = {
            "epoch": epoch,
            "lr": round(lr_used, 8),
            "train_loss": round(train_loss_sum / max(1, train_n), 6),
            "val_loss": round(val_loss, 6),
            "is_best": bool(improved),
            "score": round(score, 6),
            "best_score": round(best_score, 6),
            "score_metric": checkpoint_metric,
            "best_val_loss": round(best_val_loss, 6),
            "epoch_seconds": round(elapsed, 3),
            "val": {k: v for k, v in val_metrics.items() if k != "val_loss"},
        }
        history.append(log_row)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        _save_last(
            last_path, model, optimizer, scheduler,
            next_epoch=epoch + 1, best_val_loss=best_val_loss,
            best_epoch=best_epoch, wait=wait,
            best_score=best_score, best_score_metric=checkpoint_metric,
        )
        print(
            f"[epoch {epoch}] train_loss={log_row['train_loss']:.4f} "
            f"val_loss={log_row['val_loss']:.4f} joint_acc={val_metrics['joint_acc']:.4f} "
            f"time_mae={val_metrics['time_mae']:.4f} "
            f"time_changed={val_metrics['time_mae_changed']:.4f} best={improved} "
            f"({elapsed:.1f}s)",
            flush=True,
        )
        if wait >= patience:
            early_stopped = True
            break

    if not best_path.is_file():
        raise RuntimeError("training finished without producing a best checkpoint")

    best_model, best_meta = load_checkpoint(best_path)
    best_model.eval()
    final_val = best_meta.get("val_metrics")
    if final_val is None:
        final_val = evaluate(
            best_model, val_loader, uncertainty_threshold=uncertainty_threshold,
            time_weight=time_weight, time_changed_only=time_changed_only,
        )
    baseline = persistence_baseline(val_loader)

    sample_h, sample_dt, sample_ui = (
        torch.zeros(1, 8, 64, 64), torch.ones(1), torch.zeros(1, 48)
    )
    torch_lat = torch_latency_ms(
        best_model, sample_h, sample_dt, sample_ui, iters=latency_iters, threads=1
    )
    onnx_info: dict[str, Any] | None = None
    if export_onnx_flag:
        export_onnx(best_model, onnx_path, overwrite=onnx_path.exists())
        onnx_info = verify_and_benchmark_onnx(
            best_model, onnx_path, iters=onnx_iters, threads=1
        )

    result: dict[str, Any] = {
        "phase": 5,
        "arch": best_model.arch,
        "parameters": count_parameters(best_model),
        "data": {
            "train_sources": train_sources,
            "val_sources": val_sources,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "train_sessions": train_ds.session_summary(),
            "val_sessions": val_ds.session_summary(),
            "note": "counts come from dataset labels.jsonl source/label_source fields; "
                    "synthetic is NOT real-world accuracy",
        },
        "training": {
            "config": config,
            "epochs_run": len(history),
            "best_epoch": int(best_epoch),
            "best_val_loss": round(float(best_val_loss), 6),
            "best_score": round(float(best_score), 6),
            "best_score_metric": checkpoint_metric,
            "early_stopped": bool(early_stopped),
            "dependencies": _dep_versions(),
            "device": "cpu",
        },
        "val": final_val,
        "baseline_persistence": baseline,
        "latency": {
            "note": "batch=1, CPU 1 thread; torch and onnxruntime measured separately",
            "torch_cpu": torch_lat,
            "onnx": onnx_info,
        },
        "history": history,
        "artifacts": {
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "metrics": str(metrics_path),
            "train_log": str(log_path),
            "onnx": str(onnx_path) if export_onnx_flag else None,
        },
        "notes": notes,
    }
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FIM Predictor 1.0 structured GRU (CPU)")
    p.add_argument("--variant", default="structured",
                   help="structured (default), motion, or motion_100k / motion_250k / motion_500k")
    p.add_argument("--run-dir", default=str(TRAINING_DIR / "outputs" / "predictor" / "v1_phase5_en"))
    p.add_argument("--train-dirs", nargs="+", default=[str(TRAINING_DIR / "data" / "predictor_mix_en")])
    p.add_argument("--val-dirs", nargs="+", default=[str(TRAINING_DIR / "data" / "predictor_mix_en")])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--resume", default=None, help="path to fim_predictor_v1_last.pt")
    p.add_argument("--onnx-iters", type=int, default=100)
    p.add_argument("--latency-iters", type=int, default=100)
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--time-weight", type=float, default=1.0,
                   help="weight of time-to-change loss terms (default 1.0)")
    p.add_argument("--time-changed-only", action="store_true",
                   help="apply time/sigma loss only to changed samples (change_type != 0)")
    p.add_argument("--checkpoint-metric", choices=("val_loss", "time_mae_changed"),
                   default="val_loss",
                   help="metric used to pick the best checkpoint (default val_loss)")
    p.add_argument("--dropout", type=float, default=None,
                   help="override model dropout rate (default keeps variant preset)")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="label smoothing for the three event CE losses (default 0.0)")
    p.add_argument("--input-noise", type=float, default=0.0,
                   help="Gaussian noise std added to normalized training history only (default 0.0)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_training(
        run_dir=args.run_dir, train_dirs=args.train_dirs, val_dirs=args.val_dirs,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, seed=args.seed, patience=args.patience,
        min_delta=args.min_delta, threads=args.threads,
        max_train_samples=args.max_train_samples, max_val_samples=args.max_val_samples,
        resume=args.resume, onnx_iters=args.onnx_iters, latency_iters=args.latency_iters,
        export_onnx_flag=not args.no_onnx, variant=args.variant,
        time_weight=args.time_weight, time_changed_only=args.time_changed_only,
        checkpoint_metric=args.checkpoint_metric,
        dropout=args.dropout, label_smoothing=args.label_smoothing,
        input_noise=args.input_noise,
    )
    v = result["val"]
    b = result["baseline_persistence"]
    print(json.dumps({
        "metrics": result["artifacts"]["metrics"],
        "parameters": result["parameters"],
        "best_epoch": result["training"]["best_epoch"],
        "epochs_run": result["training"]["epochs_run"],
        "val_joint_acc": v["joint_acc"], "baseline_joint_acc": b["joint_acc"],
        "val_state_mse": v["state_mse"], "baseline_state_mse": b["state_mse"],
        "val_change_macro_f1": v["change_type_macro_f1"],
        "val_time_mae": v["time_mae"], "baseline_time_mae": b["time_mae"],
        "val_ece_change_type": v["ece_change_type"],
        "torch_latency": result["latency"]["torch_cpu"],
        "onnx": result["latency"]["onnx"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())