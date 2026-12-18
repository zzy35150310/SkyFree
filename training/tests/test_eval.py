import json

import torch

from eval import run_eval
from export import export_all
from model import FIMModel, save_checkpoint


def _make_ckpt(path):
    model = FIMModel()
    save_checkpoint(path, model, {"epoch": 0})
    return path


def test_eval_runs_and_reports(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    ckpt = _make_ckpt(tmp_path / "ckpt.pt")
    report_path = tmp_path / "eval.json"
    report = run_eval(ckpt, root, split="val", batch_size=8, device_pref="cpu",
                      report_path=report_path)
    assert report_path.exists()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["n_samples"] == 24
    for key in ("change_type_acc", "component_acc", "intent_acc",
                "change_type_macro_f1", "component_macro_f1", "intent_macro_f1",
                "joint_acc", "confidence_mean", "ece"):
        assert key in saved["metrics"]
    assert set(saved["confusion_matrices"]) == {"change_type", "component", "intent"}


def test_export_all(tiny_dataset, tmp_path):
    ckpt = _make_ckpt(tmp_path / "ckpt.pt")
    res = export_all(ckpt, tmp_path / "export", try_onnx=True)
    assert (tmp_path / "export" / "fim_weights.pt").exists()
    assert (tmp_path / "export" / "fim_torchscript.pt").exists()
    ts = torch.jit.load(res["torchscript"])
    outs = ts(torch.randn(1, 3, 128, 128), torch.randn(1, 8, 64, 64),
              torch.randn(1, 48))
    assert outs[2].shape == (1, 8)
    if res["onnx"] is not None:
        assert (tmp_path / "export" / "fim.onnx").exists()
