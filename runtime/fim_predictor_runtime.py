"""FIM Predictor 1.0 runtime wrapper（未来 1 秒界面变化预测）。

与 ``runtime/fim_ondemand.py`` 的 FIM v2（当前变化意图）不同：
  * 输入是整屏灰度缩到 64×64 的最近 8 帧历史，不需要 AX 特征；
  * 输出 **1 秒后** 的 change_type / component / intent / time_to_change /
    confidence 以及粗粒度未来状态（32×32）的统计量；
  * 只在调用方 ``observe(image)`` 时推理，不截屏、不开后台线程、不常驻；
  * 模型懒加载，默认读取 ``training/outputs/predictor/fim_predictor_1.0_proto.pt``
    （torch 直接加载；有 ONNX 需求时可在外部用 onnxruntime 导出，不强制依赖）。

注意：当前 checkpoint 是 **synthetic 合成数据** 训练的原型（验证集 joint 0.659），
运行时只作为参考上下文/影子模式，不直接用于自动执行动作。
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTOR_CHECKPOINT = (
    REPO_ROOT / "training" / "outputs" / "predictor" / "fim_predictor_1.0_proto.pt"
)
DEFAULT_HISTORY = 8
DEFAULT_SEQ_SIZE = 64
DEFAULT_DT = 1.0
STATE_SIZE = 32


def _norm(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.float32) / 255.0 - 0.5) / 0.5


def _class_names() -> tuple[list[str], list[str], list[str]]:
    try:
        from training.synth import CHANGE_TYPES, COMPONENTS, INTENTS  # type: ignore
    except Exception:  # pragma: no cover - fallback if sys.path not prepared
        import sys

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from training.synth import CHANGE_TYPES, COMPONENTS, INTENTS  # type: ignore
    return list(CHANGE_TYPES), list(COMPONENTS), list(INTENTS)


class FuturePredictor:
    """按需运行 FIM Predictor 1.0 的轻量运行时封装（线程安全由调用方保证）。"""

    def __init__(
        self,
        model: Any = None,
        checkpoint: str | Path | None = None,
        *,
        enabled: bool = True,
        history: int = DEFAULT_HISTORY,
        seq_size: int = DEFAULT_SEQ_SIZE,
        dt: float = DEFAULT_DT,
    ) -> None:
        self._model = model
        self._checkpoint = Path(checkpoint) if checkpoint else DEFAULT_PREDICTOR_CHECKPOINT
        self.enabled = bool(enabled)
        self.history = max(1, int(history))
        self.seq_size = int(seq_size)
        self.dt = float(dt)
        self.source = "injected" if model is not None else "lazy"
        self._frames: deque[np.ndarray] = deque(maxlen=self.history)
        self.load_error: str | None = None
        self.loaded_at: float | None = None
        self.observe_calls = 0
        self.infer_calls = 0
        self._last: dict[str, Any] | None = None

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self.load_error is not None:
            return None
        try:
            try:
                from training.predictor.model import load_checkpoint  # type: ignore
            except Exception:
                import sys

                if str(REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(REPO_ROOT))
                from training.predictor.model import load_checkpoint  # type: ignore
            self._model, _meta = load_checkpoint(self._checkpoint)
            self.source = str(self._checkpoint)
            self.loaded_at = time.time()
        except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash the task loop
            self.load_error = f"{type(exc).__name__}: {exc}"
            self._model = None
        return self._model

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        gray = image.convert("L").resize((self.seq_size, self.seq_size), Image.BILINEAR)
        return _norm(np.asarray(gray, dtype=np.uint8))

    def _stack(self) -> tuple[np.ndarray, int]:
        frames = list(self._frames)
        if not frames:
            raise ValueError("empty history")
        actual = len(frames)
        if len(frames) < self.history:
            frames = [frames[0]] * (self.history - len(frames)) + frames
        return np.stack(frames[-self.history:], axis=0), actual

    @staticmethod
    def _decode(out: dict[str, Any],
                change_names: list[str], component_names: list[str], intent_names: list[str]
                ) -> dict[str, Any]:
        import torch  # local import: module import stays cheap for tests

        def _vec(key: str) -> np.ndarray:
            value = out[key]
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            return np.asarray(value).reshape(-1)

        change_idx = int(_vec("change_type")[0])
        comp_idx = int(_vec("component")[0])
        intent_idx = int(_vec("intent")[0])
        change_p = _vec("change_type_probs")
        comp_p = _vec("component_probs")
        intent_p = _vec("intent_probs")
        time_val = float(_vec("time")[0])
        conf_val = float(_vec("confidence")[0])

        state = out.get("future_state")
        state_mean = state_std = state_delta = 0.0
        if state is not None:
            arr = state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)
            arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            state_mean = float(arr.mean())
            state_std = float(arr.std())
            state_delta = float(np.mean(np.abs(np.diff(arr)))) if arr.size > 1 else 0.0

        return {
            "change_type": change_names[change_idx] if 0 <= change_idx < len(change_names) else str(change_idx),
            "component": component_names[comp_idx] if 0 <= comp_idx < len(component_names) else str(comp_idx),
            "intent": intent_names[intent_idx] if 0 <= intent_idx < len(intent_names) else str(intent_idx),
            "change_type_prob": float(change_p[change_idx]) if change_idx < len(change_p) else 0.0,
            "component_prob": float(comp_p[comp_idx]) if comp_idx < len(comp_p) else 0.0,
            "intent_prob": float(intent_p[intent_idx]) if intent_idx < len(intent_p) else 0.0,
            "confidence": max(0.0, min(1.0, conf_val)),
            "time_to_change": max(0.0, time_val),
            "state_shape": [STATE_SIZE, STATE_SIZE],
            "state_mean": state_mean,
            "state_std": state_std,
            "state_delta": state_delta,
        }

    def observe(self, image: Image.Image | None, *, dt: float | None = None) -> dict[str, Any] | None:
        """把一张截图加入历史并做一次未来预测；不截屏、不开线程。"""
        if not self.enabled or image is None:
            return None
        self.observe_calls += 1
        arr = self._preprocess(image)
        self._frames.append(arr)
        stack, actual = self._stack()
        dt_val = self.dt if dt is None else float(dt)
        model = self._ensure_model()
        if model is None:
            res: dict[str, Any] = {
                "error": self.load_error or "predictor model unavailable",
                "arch": "fim_predictor_1.0_smoke",
                "history_frames": actual,
                "dt": dt_val,
                "source": self.source,
                "model_loaded": False,
            }
            self._last = res
            return res

        try:
            import torch

            change_names, comp_names, intent_names = _class_names()
            t = torch.from_numpy(stack).unsqueeze(0)
            dt_t = torch.tensor([[dt_val]], dtype=torch.float32)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.predict(t, dt_t)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.infer_calls += 1
            res = {
                "arch": "fim_predictor_1.0_smoke",
                "history_frames": actual,
                "history_used": self.history,
                "dt": dt_val,
                "latency_ms": round(latency_ms, 3),
                "source": self.source,
                "model_loaded": True,
                **self._decode(out, change_names, comp_names, intent_names),
            }
        except Exception as exc:  # noqa: BLE001
            res = {
                "error": f"predict: {type(exc).__name__}: {exc}",
                "arch": "fim_predictor_1.0_smoke",
                "history_frames": actual,
                "dt": dt_val,
                "source": self.source,
                "model_loaded": True,
            }
            self.load_error = res["error"]
        self._last = res
        return res

    def close(self) -> None:
        self._frames.clear()
        self._last = None


def format_future(future: dict[str, Any] | None) -> str:
    """把预测结果压成给 LLM/日志看的一行中文摘要。"""
    if not future:
        return ""
    if future.get("error"):
        return f"未来预测不可用（{future['error']}）"
    return (
        f"预测1s后：change={future.get('change_type')} "
        f"component={future.get('component')} intent={future.get('intent')} "
        f"约{future.get('time_to_change', 0.0):.2f}s "
        f"conf={future.get('confidence', 0.0):.2f}（影子模式，仅参考）"
    )


__all__ = [
    "DEFAULT_PREDICTOR_CHECKPOINT",
    "FuturePredictor",
    "format_future",
]