"""Export a trained FIM checkpoint to plain weights, TorchScript and (if available) ONNX."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch

from model import FIMModel, load_checkpoint
from synth import AX_DIM

TRAINING_DIR = Path(__file__).resolve().parent


class FIMExportWrapper(torch.nn.Module):
    """Returns tuple (change_logits, component_logits, intent_logits, confidence_logit)."""

    def __init__(self, model: FIMModel):
        super().__init__()
        self.model = model

    def forward(self, frame: torch.Tensor, temporal: torch.Tensor, ax: torch.Tensor):
        out = self.model(frame, temporal, ax)
        return out["change_type"], out["component"], out["intent"], out["confidence_logit"]


def export_all(checkpoint: str | Path, out_dir: str | Path,
               opset: int = 17, try_onnx: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    wrapper = FIMExportWrapper(model).eval()

    # 1) plain weights copy (with metadata)
    weights_path = out / "fim_weights.pt"
    shutil.copyfile(checkpoint, weights_path)

    # 2) TorchScript
    ts_path = out / "fim_torchscript.pt"
    example = (torch.randn(1, 3, 128, 128), torch.randn(1, 8, 64, 64),
               torch.randn(1, AX_DIM))
    traced = torch.jit.trace(wrapper, example)
    traced.save(str(ts_path))

    result: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "weights": str(weights_path),
        "torchscript": str(ts_path),
        "onnx": None,
        "opset": opset,
        "meta": meta,
    }

    if try_onnx:
        try:
            import onnx  # noqa: F401
            onnx_path = out / "fim.onnx"
            torch.onnx.export(
                wrapper, example, str(onnx_path),
                input_names=["frame", "temporal", "ax"],
                output_names=["change_type", "component", "intent", "confidence_logit"],
                dynamic_axes={
                    "frame": {0: "batch"}, "temporal": {0: "batch"}, "ax": {0: "batch"},
                    "change_type": {0: "batch"}, "component": {0: "batch"},
                    "intent": {0: "batch"}, "confidence_logit": {0: "batch"},
                },
                opset_version=opset,
                dynamo=False,
            )
            result["onnx"] = str(onnx_path)
        except Exception as e:  # optional dependency or exporter issue
            result["onnx_error"] = f"{type(e).__name__}: {e}"

    manifest_path = out / "export_manifest.json"
    manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["manifest"] = str(manifest_path)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export FIM checkpoint")
    p.add_argument("--checkpoint", default=str(TRAINING_DIR / "checkpoints" / "fim.pt"))
    p.add_argument("--out-dir", default=str(TRAINING_DIR / "outputs" / "export"))
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-onnx", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    res = export_all(args.checkpoint, args.out_dir, args.opset, try_onnx=not args.no_onnx)
    print(json.dumps({k: res[k] for k in ("weights", "torchscript", "onnx", "manifest")},
                     indent=2))
    if res.get("onnx_error"):
        print("ONNX export skipped/failed:", res["onnx_error"])


if __name__ == "__main__":
    main()
