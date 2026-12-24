"""FIM Predictor 1.0（阶段四/五选定的 v1 结构化 GRU）运行时封装。

与旧 ``runtime/fim_predictor_runtime.py``（synthetic smoke 原型）的区别：
  * 使用阶段五训练出的 ``fim_predictor_1.0_structured_gru`` checkpoint / ONNX；
  * 输入：最近 8 帧 64×64 归一化灰度历史 + dt + 可选 48 维 ui_state；
  * 输出：8 维结构化未来状态、change_type / component / intent、time_to_change、
    time_sigma、confidence、uncertainty_score / uncertainty_flag；
  * 支持 ONNX Runtime（默认优先）与 PyTorch 两种后端；加载失败/ONNX 推理异常时
    自动回退到另一后端，最终失败只返回 error dict，不影响 FIM v2 与任务主流程；
  * **影子模式（Shadow Mode）**：结果只做观察/参考，不控制鼠标键盘，也不产生可执行动作；
  * 可将每次预测与 1 秒后真实帧的 **weak_label（auto_diff）** 做差异对比并追加写入 JSONL。

注意：阶段五 checkpoint 仅在 synthetic 数据上训练；阶段六真实 1 样本评测出现高置信度
误报。因此这里的输出不是经过验证的真实世界准确率，运行时只作参考上下文。
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:  # 包内导入（pytest / runtime.*）与脚本直跑两种方式都可用
    from .fim_calibration_v1 import apply_calibration, load_calibration
except ImportError:  # pragma: no cover
    from runtime.fim_calibration_v1 import apply_calibration, load_calibration  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V1_DIR = REPO_ROOT / "models" / "fim-predictor-1.1"
DEFAULT_V1_CHECKPOINT = DEFAULT_V1_DIR / "fim-predictor-1.1-250k.pt"
DEFAULT_V1_ONNX = DEFAULT_V1_DIR / "fim-predictor-1.1-250k.onnx"
DEFAULT_V1_CALIBRATION = DEFAULT_V1_DIR / "fim-predictor-1.1-250k.calibration.json"

ARCH_V1 = "fim_predictor_1.0_structured_gru"
ARCH_V1_MOTION = "fim_predictor_1.0_structured_gru_motion"
SUPPORTED_ARCHS = (ARCH_V1, ARCH_V1_MOTION)
SEQ_LEN = 8
SEQ_SIZE = 64
UI_DIM = 48
STATE_DIM = 8
DEFAULT_DT = 1.0
DEFAULT_UNCERTAINTY_THRESHOLD = 0.55
SHADOW_HORIZON_S = 1.0
SHADOW_SCHEMA = "skyfree.predictor.shadow.v1"
# P1-1：影子记录必须有界，避免长跑时 records / JSONL 无上限增长。
DEFAULT_SHADOW_MAX_RECORDS = 256
DEFAULT_SHADOW_MAX_PENDING = 256
DEFAULT_SHADOW_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB；达到上限后停止追加，不删除旧日志

ONNX_INPUT_NAMES = ["history", "dt", "ui_state"]
ONNX_OUTPUT_NAMES = [
    "future_state", "change_type_logits", "component_logits",
    "intent_logits", "time_to_change", "time_sigma", "confidence_logit",
]

_DEFAULT_STATE_FEATURE_NAMES = (
    "changed_ratio", "mean_abs_diff", "bright_ratio", "dark_ratio",
    "brightness_delta", "contrast_delta", "layout_shift", "center_change",
)

_DATA_SOURCE_NOTE = (
    "checkpoint trained on synthetic data only; real human labels are 0; OOD/confidence "
    "calibration is fitted on synthetic train/val only; NOT validated real-world accuracy "
    "(shadow mode only)"
)


def _norm(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.float32) / 255.0 - 0.5) / 0.5


def _preprocess(image: Image.Image, size: int = SEQ_SIZE) -> np.ndarray:
    gray = image.convert("L").resize((size, size), Image.BILINEAR)
    return _norm(np.asarray(gray, dtype=np.uint8))


def _class_names() -> tuple[list[str], list[str], list[str]]:
    try:
        from training.synth import CHANGE_TYPES, COMPONENTS, INTENTS  # type: ignore
    except Exception:  # pragma: no cover - fallback when sys.path is not prepared
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from training.synth import CHANGE_TYPES, COMPONENTS, INTENTS  # type: ignore
    return list(CHANGE_TYPES), list(COMPONENTS), list(INTENTS)


def _state_feature_names() -> list[str]:
    try:
        from training.predictor.model_v1 import STATE_FEATURE_NAMES  # type: ignore
        return list(STATE_FEATURE_NAMES)
    except Exception:  # pragma: no cover
        return list(_DEFAULT_STATE_FEATURE_NAMES)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def _norm_entropy(logits: np.ndarray) -> np.ndarray:
    p = _softmax(logits)
    n = p.shape[-1]
    ent = -(p * np.log(np.clip(p, 1e-9, None))).sum(axis=-1)
    return np.clip(ent / float(math.log(float(n))), 0.0, 1.0)


def decode_onnx_outputs(
    outputs: list[np.ndarray],
    *,
    threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> dict[str, Any]:
    """把 ONNX 输出的 7 个 tensor 解码成与 ``model_v1.compute_uncertainty`` 一致的字段。"""
    if len(outputs) != len(ONNX_OUTPUT_NAMES):
        raise ValueError(f"expected {len(ONNX_OUTPUT_NAMES)} onnx outputs, got {len(outputs)}")
    future_state = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
    change_logits = np.asarray(outputs[1], dtype=np.float32).reshape(1, -1)
    component_logits = np.asarray(outputs[2], dtype=np.float32).reshape(1, -1)
    intent_logits = np.asarray(outputs[3], dtype=np.float32).reshape(1, -1)
    time_arr = np.asarray(outputs[4], dtype=np.float32).reshape(-1)
    sigma_arr = np.asarray(outputs[5], dtype=np.float32).reshape(-1)
    conf_logit = np.asarray(outputs[6], dtype=np.float32).reshape(-1)

    change_p = _softmax(change_logits)[0]
    component_p = _softmax(component_logits)[0]
    intent_p = _softmax(intent_logits)[0]
    change_idx = int(np.argmax(change_p))
    component_idx = int(np.argmax(component_p))
    intent_idx = int(np.argmax(intent_p))

    event_entropy = float(
        (_norm_entropy(change_logits)[0] + _norm_entropy(component_logits)[0]
         + _norm_entropy(intent_logits)[0]) / 3.0
    )
    max_probs = float(
        (float(change_p.max()) + float(component_p.max()) + float(intent_p.max())) / 3.0
    )
    sigmoid_conf = float(1.0 / (1.0 + math.exp(-float(conf_logit[0]))))
    confidence = float(np.clip(0.5 * sigmoid_conf + 0.5 * max_probs, 0.0, 1.0))
    time_val = max(0.0, float(time_arr[0]))
    time_sigma = float(np.clip(float(sigma_arr[0]), 0.02, 5.0))
    time_unc = float(np.clip(time_sigma / (max(time_val, 1e-3) + time_sigma + 1e-6), 0.0, 1.0))
    score = float(np.clip(
        0.55 * event_entropy + 0.25 * (1.0 - confidence) + 0.20 * time_unc,
        0.0, 1.0,
    ))
    return {
        "future_state": future_state,
        "change_type_idx": change_idx,
        "component_idx": component_idx,
        "intent_idx": intent_idx,
        "change_type_prob": float(change_p[change_idx]),
        "component_prob": float(component_p[component_idx]),
        "intent_prob": float(intent_p[intent_idx]),
        "time_to_change": time_val,
        "time_sigma": time_sigma,
        "confidence": confidence,
        "uncertainty_score": score,
        "uncertainty_flag": bool(score > float(threshold)),
        "event_entropy": event_entropy,
    }


class ShadowComparisonTracker:
    """记录影子模式预测与 1 秒后真实帧 weak_label（auto_diff）的差异。

    * 真实结果不是人工标签，记录里明确写 ``actual_label_source=weak_label_auto_diff``；
    * 只追加写入 JSONL，不覆盖已有文件；写出失败不影响预测；
    * 内存有界：``records`` 只保留最近 ``max_records`` 条（默认 256），完整指标由
      增量计数器维护；``_pending`` 同样有上限；达到日志字节上限后停止追加并标记
      ``log_truncated``，不删除或覆盖已有日志；
    * 全部指标只是弱标签对齐诊断，不能当真实世界准确率。
    """

    def __init__(
        self,
        horizon_s: float = SHADOW_HORIZON_S,
        log_path: str | Path | None = None,
        *,
        max_records: int = DEFAULT_SHADOW_MAX_RECORDS,
        max_log_bytes: int = DEFAULT_SHADOW_LOG_MAX_BYTES,
        max_pending: int = DEFAULT_SHADOW_MAX_PENDING,
    ) -> None:
        self.horizon_s = float(horizon_s)
        self.log_path = Path(log_path) if log_path else None
        self.max_records = max(1, int(max_records))
        self.max_log_bytes = int(max_log_bytes)
        self.max_pending = max(1, int(max_pending))
        self._pending: deque[dict[str, Any]] = deque()
        self.records: deque[dict[str, Any]] = deque(maxlen=self.max_records)
        self.n_predicted = 0
        self.n_compared = 0
        self.records_trimmed = 0
        self.pending_dropped = 0
        self.log_errors = 0
        self.last_log_error: str | None = None
        self.log_bytes_written = 0
        self.log_lines_written = 0
        self.log_skipped = 0
        self.log_truncated = False
        self._log_bytes: int | None = None
        # 全量对比的增量统计（不依赖被裁剪的 records）
        self._event_match_count = 0
        self._change_correct_count = 0
        self._false_positive_count = 0
        self._false_negative_count = 0
        self._uncertainty_flag_count = 0
        self._state_mse_sum = 0.0
        self._state_mse_count = 0
        self._time_abs_error_sum = 0.0
        self._time_abs_error_count = 0
        self._confidence_sum = 0.0
        self._confidence_count = 0
        self._uncertainty_score_sum = 0.0
        self._uncertainty_score_count = 0

    @staticmethod
    def _small(image: Image.Image) -> Image.Image:
        return image.convert("L").resize((SEQ_SIZE, SEQ_SIZE), Image.BILINEAR)

    @staticmethod
    def _compact_prediction(pred: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "arch", "backend", "change_type", "component", "intent",
            "change_type_prob", "component_prob", "intent_prob",
            "time_to_change", "time_sigma", "confidence",
            "uncertainty_score", "uncertainty_flag",
        )
        out = {k: pred.get(k) for k in keys}
        state = pred.get("future_state")
        if isinstance(state, (list, tuple, np.ndarray)):
            out["future_state"] = [round(float(v), 6) for v in np.asarray(state).reshape(-1)]
        return out

    def add_prediction(self, ts: float, image: Image.Image | None, prediction: dict[str, Any]) -> None:
        if image is None or not isinstance(prediction, dict) or prediction.get("error"):
            return
        self.n_predicted += 1
        if len(self._pending) >= self.max_pending:
            self._pending.popleft()
            self.pending_dropped += 1
        self._pending.append({
            "ts": float(ts),
            "image": self._small(image),
            "prediction": self._compact_prediction(prediction),
        })

    def observe(self, ts: float, image: Image.Image | None) -> list[dict[str, Any]]:
        """新帧到达时结算已到期的待比较预测，返回本次新生成的对比记录。"""
        if image is None:
            return []
        now = float(ts)
        cur_small = self._small(image)
        created: list[dict[str, Any]] = []
        while self._pending and (now - self._pending[0]["ts"]) >= self.horizon_s - 1e-6:
            item = self._pending.popleft()
            rec = self._compare(item, now, cur_small)
            evicted = len(self.records) >= self.max_records
            self.records.append(rec)
            if evicted:
                self.records_trimmed += 1
            self._update_counters(rec)
            created.append(rec)
            self._append_log(rec)
        return created

    def _update_counters(self, rec: dict[str, Any]) -> None:
        cmp_ = rec.get("comparison") or {}
        self.n_compared += 1
        if cmp_.get("event_match"):
            self._event_match_count += 1
        if cmp_.get("change_detection_correct"):
            self._change_correct_count += 1
        if cmp_.get("false_positive"):
            self._false_positive_count += 1
        if cmp_.get("false_negative"):
            self._false_negative_count += 1
        if cmp_.get("uncertainty_flag"):
            self._uncertainty_flag_count += 1
        mse = cmp_.get("state_mse")
        if mse is not None:
            self._state_mse_sum += float(mse)
            self._state_mse_count += 1
        terr = cmp_.get("time_abs_error")
        if terr is not None:
            self._time_abs_error_sum += float(terr)
            self._time_abs_error_count += 1
        conf = cmp_.get("confidence")
        if conf is not None:
            self._confidence_sum += float(conf)
            self._confidence_count += 1
        unc = cmp_.get("uncertainty_score")
        if unc is not None:
            self._uncertainty_score_sum += float(unc)
            self._uncertainty_score_count += 1

    def _compare(self, item: dict[str, Any], now: float, cur_small: Image.Image) -> dict[str, Any]:
        pred = item["prediction"]
        elapsed = now - item["ts"]
        try:
            from training.predictor.build_dataset import auto_diff_labels  # type: ignore
            from training.predictor.structured_state import structured_state_target  # type: ignore
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            actual = auto_diff_labels(item["image"], cur_small)
            actual_state = structured_state_target(item["image"], cur_small)
            actual_error = None
        except Exception as exc:  # noqa: BLE001 - comparison is diagnostic only
            actual = {
                "future_change_type": "unknown", "future_component": "unknown",
                "future_intent": "unknown", "label_confidence": 0.0, "diff": {},
            }
            actual_state = np.zeros(STATE_DIM, dtype=np.float32)
            actual_error = f"{type(exc).__name__}: {exc}"

        pred_state = np.asarray(pred.get("future_state") or [], dtype=np.float32)
        if pred_state.size == actual_state.size and pred_state.size > 0:
            state_mse = float(np.mean((pred_state - actual_state) ** 2))
        else:
            state_mse = None

        pred_changed = str(pred.get("change_type")) != "none"
        actual_changed = str(actual.get("future_change_type")) != "none"
        time_abs_error = None
        if actual_changed:
            try:
                time_abs_error = abs(float(pred.get("time_to_change") or 0.0) - float(elapsed))
            except Exception:
                time_abs_error = None

        comparison: dict[str, Any] = {
            "predicted_changed": pred_changed,
            "actual_changed": actual_changed,
            "change_detection_correct": pred_changed == actual_changed,
            "event_match": str(pred.get("change_type")) == str(actual.get("future_change_type")),
            "intent_match": str(pred.get("intent")) == str(actual.get("future_intent")),
            "false_positive": bool(pred_changed and not actual_changed),
            "false_negative": bool(not pred_changed and actual_changed),
            "state_mse": round(state_mse, 6) if state_mse is not None else None,
            "time_abs_error": round(time_abs_error, 4) if time_abs_error is not None else None,
            "confidence": pred.get("confidence"),
            "uncertainty_score": pred.get("uncertainty_score"),
            "uncertainty_flag": pred.get("uncertainty_flag"),
        }
        rec: dict[str, Any] = {
            "schema": SHADOW_SCHEMA,
            "ts": round(now, 6),
            "prediction_ts": round(item["ts"], 6),
            "elapsed_s": round(elapsed, 4),
            "horizon_s": self.horizon_s,
            "prediction": pred,
            "actual": {
                "future_change_type": actual.get("future_change_type"),
                "future_component": actual.get("future_component"),
                "future_intent": actual.get("future_intent"),
                "label_confidence": actual.get("label_confidence"),
                "diff": actual.get("diff"),
                "state": [round(float(v), 6) for v in actual_state.reshape(-1)],
                "state_feature_names": list(_DEFAULT_STATE_FEATURE_NAMES),
                "error": actual_error,
            },
            "comparison": comparison,
            "actual_label_source": "weak_label_auto_diff",
            "note": (
                "actual is weak auto_diff label from real frame difference, NOT human "
                "ground truth; shadow mode only"
            ),
        }
        return rec

    def _append_log(self, rec: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        try:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            line_bytes = line.encode("utf-8")
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._log_bytes is None:
                self._log_bytes = (
                    self.log_path.stat().st_size if self.log_path.exists() else 0
                )
            # max_log_bytes <= 0 表示不限制（默认 10MB 上限）；达到上限只停止追加，
            # 不删除、不覆盖已有日志，并用 log_truncated/log_skipped 显式记录。
            if self.max_log_bytes > 0 and self._log_bytes + len(line_bytes) > self.max_log_bytes:
                self.log_truncated = True
                self.log_skipped += 1
                self.log_bytes_written = self._log_bytes
                return
            with self.log_path.open("ab") as f:
                f.write(line_bytes)
            self._log_bytes += len(line_bytes)
            self.log_bytes_written = self._log_bytes
            self.log_lines_written += 1
        except Exception as exc:  # noqa: BLE001
            self.log_errors += 1
            self.last_log_error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        """清理待比较队列和内存中的原始记录；全量统计计数器保留，summary 仍可读。"""
        self._pending.clear()
        self.records.clear()

    def summary(self) -> dict[str, Any]:
        n = self.n_compared
        base: dict[str, Any] = {
            "n_predicted": self.n_predicted,
            "n_compared": n,
            "n_records_retained": len(self.records),
            "max_records": self.max_records,
            "records_trimmed": self.records_trimmed,
            "n_pending": len(self._pending),
            "max_pending": self.max_pending,
            "pending_dropped": self.pending_dropped,
            "horizon_s": self.horizon_s,
            "actual_label_source": "weak_label_auto_diff",
            "note": (
                "weak-label shadow diagnostics, NOT real-world accuracy; "
                "metrics aggregate all comparisons via counters, raw records are bounded"
            ),
            "log_path": str(self.log_path) if self.log_path else None,
            "log_errors": self.log_errors,
            "log_bytes_written": self.log_bytes_written,
            "log_lines_written": self.log_lines_written,
            "log_max_bytes": self.max_log_bytes,
            "log_truncated": self.log_truncated,
            "log_skipped": self.log_skipped,
        }
        if n == 0:
            return base
        base.update({
            "weak_label_event_match_rate": round(self._event_match_count / n, 6),
            "change_detection_accuracy": round(self._change_correct_count / n, 6),
            "false_positive_rate": round(self._false_positive_count / n, 6),
            "false_negative_rate": round(self._false_negative_count / n, 6),
            "uncertainty_flag_rate": round(self._uncertainty_flag_count / n, 6),
        })
        if self._state_mse_count:
            base["mean_state_mse"] = round(
                self._state_mse_sum / self._state_mse_count, 6
            )
        if self._time_abs_error_count:
            base["mean_time_abs_error"] = round(
                self._time_abs_error_sum / self._time_abs_error_count, 4
            )
        if self._confidence_count:
            base["mean_confidence"] = round(
                self._confidence_sum / self._confidence_count, 6
            )
        if self._uncertainty_score_count:
            base["mean_uncertainty_score"] = round(
                self._uncertainty_score_sum / self._uncertainty_score_count, 6
            )
        return base


class V1PredictorRuntime:
    """FIM Predictor 1.0 v1 的懒加载运行时（ONNX Runtime / PyTorch，影子模式）。"""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        onnx_path: str | Path | None = None,
        *,
        backend: str = "auto",
        enabled: bool = True,
        arch: str | None = None,
        history: int = SEQ_LEN,
        seq_size: int = SEQ_SIZE,
        ui_dim: int = UI_DIM,
        dt: float = DEFAULT_DT,
        uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
        shadow_log_path: str | Path | None = None,
        shadow_horizon_s: float = SHADOW_HORIZON_S,
        shadow_max_records: int = DEFAULT_SHADOW_MAX_RECORDS,
        shadow_log_max_bytes: int = DEFAULT_SHADOW_LOG_MAX_BYTES,
        shadow_max_pending: int = DEFAULT_SHADOW_MAX_PENDING,
        calibration_path: str | Path | None = None,
        calibration_enabled: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else DEFAULT_V1_CHECKPOINT
        self.onnx_path = Path(onnx_path) if onnx_path else DEFAULT_V1_ONNX
        if arch is not None and arch not in SUPPORTED_ARCHS:
            raise ValueError(f"unsupported arch {arch!r}; expected one of {SUPPORTED_ARCHS}")
        # 默认 250K 开源模型是 motion 架构；自定义旧 checkpoint/ONNX 默认按旧 ARCH_V1，
        # PyTorch 加载成功后会以 checkpoint 内的真实 arch 为准。
        if arch is not None:
            self._model_arch = str(arch)
        elif self.checkpoint == DEFAULT_V1_CHECKPOINT or self.onnx_path == DEFAULT_V1_ONNX:
            self._model_arch = ARCH_V1_MOTION
        else:
            self._model_arch = ARCH_V1
        self.backend = str(backend or "auto").lower().strip()
        self.enabled = bool(enabled) and self.backend != "off"
        self.history = max(1, int(history))
        self.seq_size = int(seq_size)
        self.ui_dim = int(ui_dim)
        self.dt = float(dt)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.shadow_log_path = Path(shadow_log_path) if shadow_log_path else None
        self.shadow_horizon_s = float(shadow_horizon_s)
        self.shadow_max_records = max(1, int(shadow_max_records))
        self.shadow_log_max_bytes = int(shadow_log_max_bytes)
        self.shadow_max_pending = max(1, int(shadow_max_pending))
        self._using_default_250k = (
            self.checkpoint == DEFAULT_V1_CHECKPOINT or self.onnx_path == DEFAULT_V1_ONNX
        )
        if calibration_path is not None:
            self.calibration_path: Path | None = Path(calibration_path)
        elif calibration_enabled and self._using_default_250k:
            self.calibration_path = DEFAULT_V1_CALIBRATION
        else:
            self.calibration_path = None
        self._calibration: dict[str, Any] | None = None
        self.calibration_error: str | None = None
        if self.calibration_path is not None:
            try:
                self._calibration = load_calibration(self.calibration_path)
            except Exception as exc:  # noqa: BLE001 - 校准失败不阻断推理，退化为未校准
                self.calibration_error = f"{type(exc).__name__}: {exc}"

        self._frames: deque[np.ndarray] = deque(maxlen=self.history)
        self._torch_model: Any = None
        self._onnx_session: Any = None
        self._active_backend: str | None = None
        self._onnx_disabled_reason: str | None = None

        self.load_error: str | None = None
        self.fallback_note: str | None = None
        self.loaded_at: float | None = None
        self.source: str = "lazy"
        self.observe_calls = 0
        self.infer_calls = 0
        self._last: dict[str, Any] | None = None
        self.tracker = ShadowComparisonTracker(
            horizon_s=self.shadow_horizon_s,
            log_path=self.shadow_log_path,
            max_records=self.shadow_max_records,
            max_log_bytes=self.shadow_log_max_bytes,
            max_pending=self.shadow_max_pending,
        )

    @property
    def model_loaded(self) -> bool:
        return self._active_backend is not None

    @property
    def active_backend(self) -> str | None:
        return self._active_backend

    # ------------------------------------------------------------------ loading
    def _init_onnx(self) -> None:
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"],
        )
        input_names = [i.name for i in sess.get_inputs()]
        if input_names[:3] != ONNX_INPUT_NAMES:
            raise ValueError(
                f"unexpected ONNX inputs {input_names}, expected {ONNX_INPUT_NAMES}"
            )
        self._onnx_session = sess

    def _init_torch(self) -> None:
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self.checkpoint}")
        try:
            from training.predictor.model_v1 import load_checkpoint  # type: ignore
        except Exception:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from training.predictor.model_v1 import load_checkpoint  # type: ignore
        model, _meta = load_checkpoint(self.checkpoint)
        model_arch = getattr(model, "arch", None)
        if model_arch not in SUPPORTED_ARCHS:
            raise ValueError(
                f"unsupported checkpoint arch {model_arch!r}; "
                f"expected one of {SUPPORTED_ARCHS!r}"
            )
        self._model_arch = str(model_arch)
        model.eval()
        self._torch_model = model

    def _ensure_backend(self) -> str | None:
        if self._active_backend is not None:
            return self._active_backend
        if not self.enabled:
            self.load_error = "predictor disabled"
            return None
        if self.backend not in ("auto", "onnx", "torch"):
            self.load_error = f"unknown backend {self.backend!r}"
            return None
        if self.load_error is not None and self._active_backend is None and self.loaded_at is not None:
            # 已经确定加载失败（例如显式 onnx 模式），不再反复尝试
            return None
        errors: list[str] = []
        if self.backend in ("auto", "onnx") and self._onnx_disabled_reason is None:
            try:
                self._init_onnx()
                self._active_backend = "onnx"
                self.source = str(self.onnx_path)
                self.loaded_at = time.time()
                self.load_error = None
                return "onnx"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"onnx: {type(exc).__name__}: {exc}")
                self._onnx_session = None
                if self.backend == "onnx":
                    self.load_error = " | ".join(errors)
                    self.loaded_at = time.time()
                    return None
        if self.backend in ("auto", "torch"):
            try:
                self._init_torch()
                self._active_backend = "torch"
                self.source = str(self.checkpoint)
                self.loaded_at = time.time()
                self.load_error = None
                return "torch"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"torch: {type(exc).__name__}: {exc}")
                self._torch_model = None
        self.load_error = " | ".join(errors) if errors else "predictor model unavailable"
        self.loaded_at = time.time()
        return None

    # ------------------------------------------------------------------ helpers
    def _stack(self) -> tuple[np.ndarray, int]:
        frames = list(self._frames)
        if not frames:
            raise ValueError("empty history")
        actual = len(frames)
        if len(frames) < self.history:
            frames = [frames[0]] * (self.history - len(frames)) + frames
        return np.stack(frames[-self.history:], axis=0).astype(np.float32), actual

    def _run_torch(self, stack: np.ndarray, dt_val: float, ui: np.ndarray) -> dict[str, Any]:
        import torch

        model = self._torch_model
        t = torch.from_numpy(stack).unsqueeze(0)
        dt_t = torch.tensor([dt_val], dtype=torch.float32)
        ui_t = torch.from_numpy(ui).unsqueeze(0)
        with torch.no_grad():
            out = model.predict(
                t, dt_t, ui_t, uncertainty_threshold=self.uncertainty_threshold,
            )

        def arr(key: str) -> np.ndarray:
            v = out[key]
            if hasattr(v, "detach"):
                v = v.detach().cpu().numpy()
            return np.asarray(v)

        return {
            "future_state": arr("future_state").reshape(-1).astype(np.float32),
            "change_type_idx": int(arr("change_type").reshape(-1)[0]),
            "component_idx": int(arr("component").reshape(-1)[0]),
            "intent_idx": int(arr("intent").reshape(-1)[0]),
            "change_type_prob": float(arr("change_type_probs").reshape(-1)[
                int(arr("change_type").reshape(-1)[0])
            ]),
            "component_prob": float(arr("component_probs").reshape(-1)[
                int(arr("component").reshape(-1)[0])
            ]),
            "intent_prob": float(arr("intent_probs").reshape(-1)[
                int(arr("intent").reshape(-1)[0])
            ]),
            "time_to_change": float(arr("time_to_change").reshape(-1)[0]),
            "time_sigma": float(arr("time_sigma").reshape(-1)[0]),
            "confidence": float(arr("confidence").reshape(-1)[0]),
            "uncertainty_score": float(arr("uncertainty_score").reshape(-1)[0]),
            "uncertainty_flag": bool(arr("uncertainty_flag").reshape(-1)[0]),
            "event_entropy": float(arr("event_entropy").reshape(-1)[0]),
        }

    def _run_onnx(self, stack: np.ndarray, dt_val: float, ui: np.ndarray) -> dict[str, Any]:
        inputs = {
            "history": stack[None, ...].astype(np.float32),
            "dt": np.asarray([dt_val], dtype=np.float32),
            "ui_state": ui.reshape(1, self.ui_dim).astype(np.float32),
        }
        outputs = self._onnx_session.run(ONNX_OUTPUT_NAMES, inputs)
        return decode_onnx_outputs(outputs, threshold=self.uncertainty_threshold)

    def _run_inference(self, stack: np.ndarray, dt_val: float, ui: np.ndarray
                       ) -> tuple[dict[str, Any], str, float]:
        last_exc: Exception | None = None
        for attempt in range(2):
            backend_used = self._ensure_backend()
            if backend_used is None:
                raise RuntimeError(self.load_error or "predictor model unavailable")
            t0 = time.perf_counter()
            try:
                if backend_used == "onnx":
                    raw = self._run_onnx(stack, dt_val, ui)
                else:
                    raw = self._run_torch(stack, dt_val, ui)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if self._calibration is not None:
                    try:
                        # 校准只做后处理，不计入模型推理延迟
                        raw = apply_calibration(raw, stack, self._calibration)
                    except Exception as exc:  # noqa: BLE001 - 失败时保持未校准结果
                        self.calibration_error = (
                            f"apply: {type(exc).__name__}: {exc}"
                        )
                return raw, backend_used, latency_ms
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if (backend_used == "onnx" and self.backend == "auto" and attempt == 0):
                    # ONNX 推理失败 → 禁用 ONNX，自动回退 PyTorch 重试
                    self._onnx_disabled_reason = f"onnx inference failed: {type(exc).__name__}: {exc}"
                    self.fallback_note = self._onnx_disabled_reason
                    self._active_backend = None
                    self._onnx_session = None
                    self.loaded_at = None
                    continue
                raise
        raise RuntimeError(f"predictor inference failed: {last_exc}")

    def _pack_result(
        self,
        raw: dict[str, Any],
        *,
        backend_used: str,
        latency_ms: float,
        actual_frames: int,
        dt_val: float,
    ) -> dict[str, Any]:
        change_names, comp_names, intent_names = _class_names()
        change_idx = int(raw["change_type_idx"])
        comp_idx = int(raw["component_idx"])
        intent_idx = int(raw["intent_idx"])
        state = np.asarray(raw["future_state"], dtype=np.float32).reshape(-1)
        res: dict[str, Any] = {
            "arch": self._model_arch,
            "model_loaded": True,
            "backend": backend_used,
            "source": self.source,
            "history_frames": actual_frames,
            "history_used": self.history,
            "dt": dt_val,
            "latency_ms": round(latency_ms, 3),
            "change_type": change_names[change_idx] if 0 <= change_idx < len(change_names) else str(change_idx),
            "component": comp_names[comp_idx] if 0 <= comp_idx < len(comp_names) else str(comp_idx),
            "intent": intent_names[intent_idx] if 0 <= intent_idx < len(intent_names) else str(intent_idx),
            "change_type_prob": round(float(raw["change_type_prob"]), 6),
            "component_prob": round(float(raw["component_prob"]), 6),
            "intent_prob": round(float(raw["intent_prob"]), 6),
            "future_state": [round(float(v), 6) for v in state],
            "state_feature_names": _state_feature_names(),
            "time_to_change": round(float(raw["time_to_change"]), 6),
            "time_sigma": round(float(raw["time_sigma"]), 6),
            "confidence": round(float(raw["confidence"]), 6),
            "uncertainty_score": round(float(raw["uncertainty_score"]), 6),
            "uncertainty_flag": bool(raw["uncertainty_flag"]),
            "uncertainty_threshold": raw.get(
                "uncertainty_threshold_effective", self.uncertainty_threshold
            ),
            "event_entropy": round(float(raw["event_entropy"]), 6),
            "calibration_applied": bool(raw.get("calibration_applied", False)),
            # 影子模式/安全约束：永远只读参考，不携带任何可执行动作
            "shadow_mode": True,
            "authority": "observe_only",
            "may_execute": False,
            "requires_policy_review": True,
            "data_source_note": _DATA_SOURCE_NOTE,
        }
        if raw.get("calibration_applied"):
            res["confidence_raw"] = round(float(raw["confidence_raw"]), 6)
            res["uncertainty_score_raw"] = round(float(raw["uncertainty_score_raw"]), 6)
            res["uncertainty_flag_raw"] = bool(raw["uncertainty_flag_raw"])
            res["ood_score"] = round(float(raw["ood_score"]), 4)
            res["ood_flag"] = bool(raw["ood_flag"])
        if self.fallback_note:
            res["fallback_note"] = self.fallback_note
        return res

    # ------------------------------------------------------------------ public
    def observe(
        self,
        image: Image.Image | None,
        *,
        dt: float | None = None,
        ui_state: np.ndarray | list[float] | None = None,
        ts: float | None = None,
    ) -> dict[str, Any] | None:
        """加入一帧历史并做一次未来预测；不截屏、不开线程、不执行任何动作。"""
        if not self.enabled or image is None:
            return None
        self.observe_calls += 1
        dt_val = self.dt if dt is None else float(dt)
        self._frames.append(_preprocess(image, self.seq_size))
        stack, actual_frames = self._stack()
        try:
            if ui_state is None:
                ui = np.zeros(self.ui_dim, dtype=np.float32)
            else:
                ui = np.asarray(ui_state, dtype=np.float32).reshape(-1)
                if ui.shape[0] != self.ui_dim:
                    raise ValueError(f"ui_state must have {self.ui_dim} dims, got {ui.shape[0]}")
        except Exception as exc:  # noqa: BLE001
            res = self._error_result(f"ui_state: {type(exc).__name__}: {exc}",
                                     actual_frames=actual_frames, dt_val=dt_val)
            self._last = res
            return res

        ts_val = time.time() if ts is None else float(ts)
        # 先结算到期的历史预测（与当前真实帧对比），再把本次预测加入待比较队列
        self.tracker.observe(ts_val, image)
        try:
            raw, backend_used, latency_ms = self._run_inference(stack, dt_val, ui)
            self.infer_calls += 1
            res = self._pack_result(
                raw, backend_used=backend_used, latency_ms=latency_ms,
                actual_frames=actual_frames, dt_val=dt_val,
            )
            self.tracker.add_prediction(ts_val, image, res)
            res["shadow_compared"] = self.tracker.n_compared
            self._last = res
            return res
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            res = self._error_result(f"predict: {type(exc).__name__}: {exc}",
                                     actual_frames=actual_frames, dt_val=dt_val)
            if self.load_error is None:
                self.load_error = res["error"]
            self._last = res
            return res

    def _error_result(self, error: str, *, actual_frames: int, dt_val: float) -> dict[str, Any]:
        res: dict[str, Any] = {
            "arch": self._model_arch,
            "model_loaded": self.model_loaded,
            "backend": self._active_backend or self.backend,
            "source": self.source,
            "error": error,
            "history_frames": actual_frames,
            "history_used": self.history,
            "dt": dt_val,
            "shadow_mode": True,
            "authority": "observe_only",
            "may_execute": False,
            "requires_policy_review": True,
            "data_source_note": _DATA_SOURCE_NOTE,
        }
        if self.fallback_note:
            res["fallback_note"] = self.fallback_note
        return res

    def summary(self) -> dict[str, Any]:
        return {
            "arch": self._model_arch,
            "enabled": self.enabled,
            "backend_requested": self.backend,
            "backend_active": self._active_backend,
            "source": self.source,
            "model_loaded": self.model_loaded,
            "load_error": self.load_error,
            "fallback_note": self.fallback_note,
            "observe_calls": self.observe_calls,
            "infer_calls": self.infer_calls,
            "shadow": self.tracker.summary(),
            "calibration": {
                "path": str(self.calibration_path) if self.calibration_path else None,
                "loaded": self._calibration is not None,
                "error": self.calibration_error,
            },
        }

    def close(self) -> None:
        self._frames.clear()
        self.tracker.close()
        self._last = None
        self._torch_model = None
        self._onnx_session = None
        self._active_backend = None


def format_future_v1(future: dict[str, Any] | None) -> str:
    """把 v1 预测结果压成给 LLM/日志看的一行中文摘要（明确影子模式）。"""
    if not future:
        return ""
    if future.get("error"):
        return f"未来预测不可用（{future['error']}）"
    flag = " ⚠不确定" if future.get("uncertainty_flag") else ""
    return (
        f"预测1s后：change={future.get('change_type')} "
        f"component={future.get('component')} intent={future.get('intent')} "
        f"约{float(future.get('time_to_change', 0.0) or 0.0):.2f}s "
        f"conf={float(future.get('confidence', 0.0) or 0.0):.2f} "
        f"unc={float(future.get('uncertainty_score', 0.0) or 0.0):.2f}{flag} "
        f"backend={future.get('backend', '?')}（影子模式，仅参考，不执行动作）"
    )


__all__ = [
    "ARCH_V1",
    "ARCH_V1_MOTION",
    "SUPPORTED_ARCHS",
    "DEFAULT_V1_CHECKPOINT",
    "DEFAULT_V1_ONNX",
    "ONNX_INPUT_NAMES",
    "ONNX_OUTPUT_NAMES",
    "SHADOW_HORIZON_S",
    "SHADOW_SCHEMA",
    "DEFAULT_SHADOW_MAX_RECORDS",
    "DEFAULT_SHADOW_MAX_PENDING",
    "DEFAULT_SHADOW_LOG_MAX_BYTES",
    "ShadowComparisonTracker",
    "V1PredictorRuntime",
    "decode_onnx_outputs",
    "format_future_v1",
]