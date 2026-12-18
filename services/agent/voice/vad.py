"""Voice activity detection: pure-Python energy VAD + optional model adapters."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

VADEventType = Literal["speech_start", "speech_end"]


@dataclass
class VADConfig:
    frame_ms: int = 20
    energy_threshold: float = 0.02
    speech_start_ms: int = 60
    # Endpoint silence; recommended 300-500ms for low-latency Chinese dialogue.
    silence_ms: int = 400
    min_speech_ms: int = 100


@dataclass
class VADEvent:
    type: VADEventType
    at_ms: int
    speech_ms: int = 0


def frame_energy(frame: Sequence[float]) -> float:
    if not frame:
        return 0.0
    return math.sqrt(sum(float(x) * float(x) for x in frame) / len(frame))


class EnergyVAD:
    """Frame-driven RMS energy VAD. Feed fixed-size frames (frame_ms each)."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self.reset()

    def reset(self) -> None:
        self.is_speech = False
        self.now_ms = 0
        self._voiced_ms = 0
        self._silence_ms = 0
        self._speech_ms = 0

    def feed(self, frame: Sequence[float]) -> list[VADEvent]:
        events: list[VADEvent] = []
        cfg = self.config
        self.now_ms += cfg.frame_ms
        loud = frame_energy(frame) >= cfg.energy_threshold
        if loud:
            self._silence_ms = 0
            if self.is_speech:
                self._speech_ms += cfg.frame_ms
            else:
                self._voiced_ms += cfg.frame_ms
                if self._voiced_ms >= cfg.speech_start_ms:
                    self.is_speech = True
                    self._speech_ms = self._voiced_ms
                    events.append(VADEvent("speech_start", self.now_ms, self._speech_ms))
        else:
            self._voiced_ms = 0
            if self.is_speech:
                self._silence_ms += cfg.frame_ms
                self._speech_ms += cfg.frame_ms
                if self._silence_ms >= cfg.silence_ms:
                    self.is_speech = False
                    speech_ms = self._speech_ms - self._silence_ms
                    self._silence_ms = 0
                    self._speech_ms = 0
                    if speech_ms >= cfg.min_speech_ms:
                        events.append(VADEvent("speech_end", self.now_ms, speech_ms))
        return events


class VADAdapter:
    """Interface for model-based VAD backends (Silero / sherpa-onnx)."""

    def reset(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def feed(self, frame: Sequence[float]) -> list[VADEvent]:  # pragma: no cover - interface
        raise NotImplementedError


class SileroVADAdapter(VADAdapter):
    """Placeholder for silero-vad via onnxruntime (lazy dependency).

    Expected usage: load ``silero_vad.onnx`` with onnxruntime and maintain the
    LSTM hidden state across 512-sample (32ms @16k) frames.
    """

    def __init__(self, model_path: str | None = None, silence_ms: int = 400) -> None:
        self.model_path = model_path
        self.silence_ms = silence_ms
        self._impl: Any = None

    def _load(self) -> Any:
        if self._impl is not None:
            return self._impl
        try:
            import onnxruntime  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "SileroVADAdapter requires onnxruntime + a silero_vad.onnx model"
            ) from exc
        raise NotImplementedError("Silero ONNX inference is not wired in this skeleton")

    def reset(self) -> None:  # pragma: no cover - optional dep
        self._impl = None

    def feed(self, frame: Sequence[float]) -> list[VADEvent]:  # pragma: no cover - optional dep
        self._load()
        return []


class SherpaOnnxVADAdapter(VADAdapter):
    """Placeholder for sherpa-onnx VAD (lazy dependency on ``sherpa_onnx``)."""

    def __init__(self, model_path: str | None = None, silence_ms: int = 400) -> None:
        self.model_path = model_path
        self.silence_ms = silence_ms

    def _load(self) -> Any:
        try:
            import sherpa_onnx  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "SherpaOnnxVADAdapter requires `pip install sherpa-onnx`"
            ) from exc
        raise NotImplementedError("sherpa-onnx VAD is not wired in this skeleton")

    def reset(self) -> None:  # pragma: no cover - optional dep
        pass

    def feed(self, frame: Sequence[float]) -> list[VADEvent]:  # pragma: no cover - optional dep
        self._load()
        return []
