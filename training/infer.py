"""FIM (Frame Intent Model) inference wrapper.

Supports:
  * trained PyTorch checkpoint (``fim.pt`` / ``fim_weights.pt``)
  * ONNX model (requires ``onnxruntime``)
  * ``FIMStub`` rule-based predictor for offline demos/tests without torch

Public result shape::

    {"change_type": str, "component": str, "intent": str, "confidence": float}
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image

CHANGE_TYPES = [
    "none", "appear", "disappear", "text_change",
    "focus", "modal", "loading", "scroll", "selection",
]
COMPONENTS = [
    "button", "textfield", "searchbox", "menu",
    "item", "link", "dialog", "canvas", "unknown",
]
INTENTS = [
    "idle", "type", "click", "scroll",
    "wait", "confirm", "dismiss", "navigate",
]

IMAGE_SIZE = 128
SEQ_LEN = 8
SEQ_SIZE = 64
AX_DIM = 48

TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = TRAINING_DIR / "checkpoints" / "fim.pt"
DEFAULT_ONNX = TRAINING_DIR / "outputs" / "export" / "fim.onnx"


class FIMError(RuntimeError):
    """Raised when FIM inference cannot be configured or executed."""


def _open_image(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"image not found: {path}")
        return Image.open(path).convert("RGB")
    if hasattr(image, "convert") and hasattr(image, "size"):
        return image.convert("RGB")
    raise TypeError(f"unsupported image type: {type(image)!r}")


def _result(change_type: str, component: str, intent: str, confidence: float) -> dict[str, Any]:
    return {
        "change_type": str(change_type),
        "component": str(component),
        "intent": str(intent),
        "confidence": round(max(0.0, min(1.0, float(confidence))), 6),
    }


class FIMStub:
    """Rule-based FIM substitute so the CLI/demo can run without torch."""

    source = "stub"

    def __init__(
        self,
        *,
        change_type: str | None = None,
        component: str | None = None,
        intent: str | None = None,
        confidence: float = 0.6,
    ) -> None:
        self._fixed = {
            "change_type": change_type,
            "component": component,
            "intent": intent,
        }
        self._confidence = confidence

    def predict(self, image: Any, *, temporal: Any = None, ax: Any = None) -> dict[str, Any]:
        if self._fixed["change_type"] is not None:
            return _result(
                self._fixed["change_type"] or "none",
                self._fixed["component"] or "unknown",
                self._fixed["intent"] or "idle",
                self._confidence,
            )
        if image is None:
            return _result("none", "unknown", "idle", 0.2)
        if isinstance(image, (str, Path)) and not Path(image).exists():
            raise FileNotFoundError(f"image not found: {image}")
        try:
            img = _open_image(image)
        except FileNotFoundError:
            raise
        except Exception:
            return _result("none", "unknown", "idle", 0.2)
        small = img.resize((16, 16), Image.BILINEAR)
        pixels = list(small.getdata())
        n = max(1, len(pixels))
        mean = sum((r + g + b) / 3.0 for r, g, b in pixels) / n
        var = sum(((r + g + b) / 3.0 - mean) ** 2 for r, g, b in pixels) / n
        std = var ** 0.5
        if mean < 8.0 and std < 4.0:
            return _result("none", "unknown", "idle", 0.35)
        if std > 45.0:
            return _result("appear", "button", "click", 0.62)
        if mean > 200.0:
            return _result("focus", "textfield", "type", 0.55)
        return _result("text_change", "item", "click", 0.5)


class FIMInferencer:
    """Unified checkpoint/ONNX FIM predictor."""

    def __init__(self, source: str | Path, *, kind: str = "auto", device: str = "cpu") -> None:
        self.path = Path(source)
        self.kind = kind
        self.device = device
        self.source = str(self.path)
        self._classes = {
            "change_type": CHANGE_TYPES,
            "component": COMPONENTS,
            "intent": INTENTS,
        }
        self._model: Any = None
        self._session: Any = None
        if not self.path.exists():
            raise FileNotFoundError(
                f"FIM model not found: {self.path}. "
                "Train/export a model first (training/train.py, training/export.py) "
                "or use FIMStub for offline demos."
            )
        resolved = kind
        if resolved == "auto":
            resolved = "onnx" if self.path.suffix.lower() == ".onnx" else "checkpoint"
        if resolved == "onnx":
            self._init_onnx()
        elif resolved == "checkpoint":
            self._init_checkpoint()
        else:
            raise ValueError(f"unknown FIM kind: {kind!r}")

    def _init_checkpoint(self) -> None:
        try:
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on env
            raise FIMError(
                "checkpoint inference requires torch; use the training venv "
                "(training/.venv) or FIMStub"
            ) from exc
        training_dir = str(TRAINING_DIR)
        if training_dir not in sys.path:
            sys.path.insert(0, training_dir)
        try:
            from model import load_checkpoint  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise FIMError(f"failed to import training model: {exc}") from exc
        try:
            model, _meta = load_checkpoint(self.path, map_location="cpu")
        except Exception as exc:
            raise FIMError(f"failed to load checkpoint {self.path}: {exc}") from exc
        self._model = model.eval()
        self._device = torch.device("cpu")

    def _init_onnx(self) -> None:
        try:
            import onnxruntime  # type: ignore
        except Exception as exc:
            raise FIMError(
                "ONNX inference requires onnxruntime (not installed); "
                "install onnxruntime or use the .pt checkpoint"
            ) from exc
        try:
            self._session = onnxruntime.InferenceSession(str(self.path))
        except Exception as exc:
            raise FIMError(f"failed to load ONNX model {self.path}: {exc}") from exc

    def _prepare(self, image: Any, temporal: Any, ax: Any):
        import torch

        img = _open_image(image)
        if img.size != (IMAGE_SIZE, IMAGE_SIZE):
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        raw = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float()
        frame = (raw / 255.0 - 0.5) / 0.5
        frame = frame.reshape(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1).unsqueeze(0)

        if temporal is None:
            temporal_t = torch.full((1, SEQ_LEN, SEQ_SIZE, SEQ_SIZE), -1.0)
        else:
            t = torch.as_tensor(temporal).float()
            if t.ndim == 3:
                t = t.unsqueeze(0)
            if t.max() > 1.0:
                t = (t / 255.0 - 0.5) / 0.5
            if tuple(t.shape) != (1, SEQ_LEN, SEQ_SIZE, SEQ_SIZE):
                raise ValueError(
                    f"temporal must be {(SEQ_LEN, SEQ_SIZE, SEQ_SIZE)}, got {tuple(t.shape)}"
                )
            temporal_t = t

        if ax is None:
            ax_t = torch.zeros((1, AX_DIM), dtype=torch.float32)
        else:
            ax_t = torch.as_tensor(ax).float()
            if ax_t.ndim == 1:
                ax_t = ax_t.unsqueeze(0)
            if tuple(ax_t.shape) != (1, AX_DIM):
                raise ValueError(f"ax must be ({AX_DIM},), got {tuple(ax_t.shape)}")
        return frame, temporal_t, ax_t

    def predict(self, image: Any, *, temporal: Any = None, ax: Any = None) -> dict[str, Any]:
        frame, temporal_t, ax_t = self._prepare(image, temporal, ax)
        if self._model is not None:
            import torch

            with torch.no_grad():
                preds = self._model.predict(frame, temporal_t, ax_t)
            return _result(
                self._classes["change_type"][int(preds["change_type"][0])],
                self._classes["component"][int(preds["component"][0])],
                self._classes["intent"][int(preds["intent"][0])],
                float(preds["confidence"][0]),
            )
        if self._session is not None:
            import numpy as np  # type: ignore

            feeds = {
                "frame": frame.numpy(),
                "temporal": temporal_t.numpy(),
                "ax": ax_t.numpy(),
            }
            outs = self._session.run(None, feeds)
            change_idx = int(np.argmax(outs[0][0]))
            comp_idx = int(np.argmax(outs[1][0]))
            intent_idx = int(np.argmax(outs[2][0]))
            conf_logit = float(outs[3][0][0])
            conf_head = 1.0 / (1.0 + np.exp(-conf_logit))

            def _maxp(logits: Any) -> float:
                arr = np.asarray(logits[0], dtype=np.float64)
                e = np.exp(arr - arr.max())
                return float((e / e.sum()).max())

            mean_p = (_maxp(outs[0]) + _maxp(outs[1]) + _maxp(outs[2])) / 3.0
            conf = 0.5 * conf_head + 0.5 * mean_p
            return _result(
                self._classes["change_type"][change_idx],
                self._classes["component"][comp_idx],
                self._classes["intent"][intent_idx],
                conf,
            )
        raise FIMError("FIM model is not initialized")


def load_fim(source: str | Path | None = None, *, kind: str = "auto", device: str = "cpu") -> FIMInferencer:
    """Load a FIM model from checkpoint or ONNX path (clear error if missing)."""
    path = Path(source) if source is not None else DEFAULT_CHECKPOINT
    return FIMInferencer(path, kind=kind, device=device)


__all__ = [
    "AX_DIM",
    "CHANGE_TYPES",
    "COMPONENTS",
    "DEFAULT_CHECKPOINT",
    "DEFAULT_ONNX",
    "FIMError",
    "FIMInferencer",
    "FIMStub",
    "INTENTS",
    "load_fim",
]
