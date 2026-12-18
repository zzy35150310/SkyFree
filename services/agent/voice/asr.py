"""ASR adapter interface with FakeASR and lazy optional backends."""
from __future__ import annotations

from typing import Sequence


class ASRError(RuntimeError):
    pass


class ASRAdapter:
    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        raise NotImplementedError


class FakeASR(ASRAdapter):
    """Deterministic ASR for tests: pops queued transcripts and records audio."""

    def __init__(self, transcripts: Sequence[str] | None = None) -> None:
        self._queue: list[str] = list(transcripts or [])
        self.calls: list[list[float]] = []

    def enqueue(self, text: str) -> None:
        self._queue.append(text)

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        self.calls.append(list(audio))
        if self._queue:
            return self._queue.pop(0)
        return ""


class AppleSpeechASR(ASRAdapter):
    """Placeholder for Apple Speech / SpeechAnalyzer (macOS 26+ SpeechAnalyzer).

    Intended integration: a small Swift/ObjC helper binary (or PyObjC
    ``Speech`` framework binding) that streams PCM from stdin and prints
    partial/final transcripts as JSON lines on stdout. Lazy-loaded: no
    dependency is imported until ``transcribe`` is called.
    """

    def __init__(self, helper_path: str | None = None, locale: str = "zh-CN") -> None:
        self.helper_path = helper_path
        self.locale = locale

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        try:
            import Speech  # type: ignore  # PyObjC, optional
        except ImportError as exc:  # pragma: no cover - macOS-only optional dep
            raise ASRError(
                "AppleSpeechASR requires PyObjC Speech framework or a Swift helper; "
                "set helper_path to a compiled SpeechAnalyzer CLI"
            ) from exc
        raise NotImplementedError("Apple Speech helper bridge is not wired in this skeleton")


class SherpaOnnxASR(ASRAdapter):
    """Placeholder for sherpa-onnx streaming ASR (lazy dependency)."""

    def __init__(self, model_dir: str | None = None) -> None:
        self.model_dir = model_dir

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        try:
            import sherpa_onnx  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ASRError(
                "SherpaOnnxASR requires `pip install sherpa-onnx` and a model dir"
            ) from exc
        raise NotImplementedError("sherpa-onnx ASR is not wired in this skeleton")


class SenseVoiceASR(ASRAdapter):
    """Placeholder for SenseVoice (FunAudioLLM) via funasr/onnxruntime (lazy)."""

    def __init__(self, model_dir: str | None = None) -> None:
        self.model_dir = model_dir

    def transcribe(self, audio: Sequence[float], sample_rate: int = 16000) -> str:
        try:
            import funasr  # type: ignore  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ASRError(
                "SenseVoiceASR requires `pip install funasr` (or the sherpa-onnx "
                "SenseVoice ONNX export)"
            ) from exc
        raise NotImplementedError("SenseVoice inference is not wired in this skeleton")
