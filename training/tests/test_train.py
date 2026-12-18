import json

import torch

from dataset import FIMDataset
from model import FIMModel
from train import parse_args, train, train_step


def _batch_from_dataset(ds, idxs):
    items = [ds[i] for i in idxs]
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


def test_one_step_loss_decreases_on_fixed_batch(tiny_dataset):
    root, _ = tiny_dataset
    ds = FIMDataset(root, "train")
    batch = _batch_from_dataset(ds, list(range(8)))
    model = FIMModel()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    device = torch.device("cpu")
    first = train_step(model, opt, batch, device)["loss_total"]
    for _ in range(6):
        last = train_step(model, opt, batch, device)["loss_total"]
    assert last < first


def test_train_cli_end_to_end(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    out = tmp_path / "fim.pt"
    metrics = tmp_path / "metrics.json"
    args = parse_args([
        "--data-dir", str(root), "--epochs", "1", "--batch-size", "16",
        "--device", "cpu", "--out", str(out), "--metrics", str(metrics),
        "--max-train", "32", "--max-val", "16",
    ])
    report = train(args)
    assert out.exists() and metrics.exists()
    saved = json.loads(metrics.read_text(encoding="utf-8"))
    for key in ("change_type_acc", "component_acc", "intent_acc",
                "change_type_macro_f1", "component_macro_f1", "intent_macro_f1"):
        assert key in saved["best_val"]
    assert saved["params"] < 5_000_000
    assert len(report["history"]) == 1
