"""Low-latency Chinese voice interaction pipeline state machine.

States: idle -> listening -> thinking -> speaking -> listening.
Supports push-to-talk, wake-word and VAD endpointing modes plus barge-in.
"""
from __future__ import annotations

import asyncio
import inspect
from enum import Enum
from typing import Any, Awaitable, Callable, Sequence

from .asr import ASRAdapter, AppleSpeechASR, FakeASR
from .kws import KeywordMatcher, KWSResult
from .tts import AVSpeechTTS, FakeTTS, TTSAdapter, split_sentences
from .vad import EnergyVAD, VADAdapter, VADConfig, VADEvent

CommandCallback = Callable[[str], str | None | Awaitable[str | None]]
InterruptCallback = Callable[[], Any]


class VoiceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class InputMode(str, Enum):
    PTT = "ptt"
    WAKE_WORD = "wake_word"
    VAD = "vad"


class VoicePipeline:
    def __init__(
        self,
        on_command: CommandCallback,
        on_interrupt: InterruptCallback | None = None,
        *,
        vad: VADAdapter | None = None,
        asr: ASRAdapter | None = None,
        tts: TTSAdapter | None = None,
        kws: KeywordMatcher | None = None,
        mode: InputMode | str = InputMode.VAD,
        require_wake_word: bool = False,
        barge_in: bool = True,
        sample_rate: int = 16000,
        vad_config: VADConfig | None = None,
    ) -> None:
        self.on_command = on_command
        self.on_interrupt = on_interrupt
        self.vad: VADAdapter = vad or EnergyVAD(vad_config)
        self.asr = asr or FakeASR()
        self.tts = tts or FakeTTS()
        self.kws = kws or KeywordMatcher()
        self.mode = InputMode(mode)
        self.require_wake_word = require_wake_word or self.mode is InputMode.WAKE_WORD
        self.barge_in = barge_in
        self.sample_rate = sample_rate

        self.state: VoiceState = VoiceState.IDLE
        self.last_error: str | None = None
        self._ptt_active = False
        self._audio_buffer: list[float] = []
        self._generation = 0
        self._command_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.state = VoiceState.LISTENING
        self._reset_capture()

    async def stop(self) -> None:
        self._generation += 1
        await self._cancel_task()
        self.state = VoiceState.IDLE
        self._ptt_active = False
        self._audio_buffer = []
        self.vad.reset()

    def _reset_capture(self) -> None:
        self.vad.reset()
        self._audio_buffer = []

    async def _cancel_task(self) -> None:
        task, self._command_task = self._command_task, None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    # ------------------------------------------------------------------ audio input
    async def feed_audio(self, frame: Sequence[float]) -> list[VADEvent]:
        """Feed one VAD frame (float PCM, -1..1). Returns emitted VAD events."""
        if self.state is VoiceState.IDLE:
            return []
        if self._ptt_active:
            self._audio_buffer.extend(float(x) for x in frame)
            return []
        if self.state is VoiceState.SPEAKING:
            events = self.vad.feed(frame)
            if self.barge_in and any(e.type == "speech_start" for e in events):
                await self._barge_in()
            return events
        if self.state is VoiceState.THINKING:
            return []
        if self.state is VoiceState.LISTENING:
            events = self.vad.feed(frame)
            self._audio_buffer.extend(float(x) for x in frame)
            for ev in events:
                if ev.type == "speech_end":
                    await self._handle_speech_end()
                    break
            return events
        return []

    async def _handle_speech_end(self) -> None:
        audio = self._audio_buffer
        self._audio_buffer = []
        text = self.asr.transcribe(audio, self.sample_rate)
        if text and text.strip():
            await self.handle_transcript(text)

    # ------------------------------------------------------------------ text input
    async def handle_transcript(self, text: str) -> KWSResult:
        """Process a final transcript (from ASR or direct text input)."""
        if self.state is VoiceState.IDLE:
            return KWSResult()
        res = self.kws.match(text)
        if res.kind == "interrupt":
            if self.state in (VoiceState.SPEAKING, VoiceState.THINKING):
                await self._barge_in()
            else:
                self._reset_capture()
            return res

        command = (text or "").strip()
        if self.require_wake_word:
            if res.kind != "wake":
                return res
            command = res.remainder
        elif res.kind == "wake" and res.remainder:
            command = res.remainder
        if not command:
            return res
        self._start_command(command)
        return res

    feed_transcript = handle_transcript

    # ------------------------------------------------------------------ PTT
    async def push_to_talk_start(self) -> None:
        if self.state in (VoiceState.SPEAKING, VoiceState.THINKING):
            await self._barge_in()
        self._ptt_active = True
        self.state = VoiceState.LISTENING
        self._reset_capture()

    async def push_to_talk_end(self) -> None:
        self._ptt_active = False
        audio = self._audio_buffer
        self._audio_buffer = []
        text = self.asr.transcribe(audio, self.sample_rate)
        if text and text.strip():
            await self.handle_transcript(text)
        elif self.state is VoiceState.LISTENING:
            self._reset_capture()

    # ------------------------------------------------------------------ command / TTS
    def _start_command(self, command: str) -> None:
        self._generation += 1
        gen = self._generation
        if self._command_task and not self._command_task.done():
            self._command_task.cancel()
        self.state = VoiceState.THINKING
        self._command_task = asyncio.create_task(self._run_command(command, gen))

    async def _run_command(self, command: str, gen: int) -> None:
        try:
            result = self.on_command(command)
            if inspect.isawaitable(result):
                result = await result
            if gen != self._generation:
                return
            reply = (result or "").strip()
            if not reply:
                self.state = VoiceState.LISTENING
                self._reset_capture()
                return
            self.state = VoiceState.SPEAKING
            self.vad.reset()
            self._audio_buffer = []
            for sentence in split_sentences(reply):
                if gen != self._generation:
                    return
                async for _chunk in self.tts.stream(sentence):
                    if gen != self._generation:
                        return
            if gen == self._generation:
                self.state = VoiceState.LISTENING
                self._reset_capture()
        except asyncio.CancelledError:
            if gen == self._generation:
                self.state = VoiceState.LISTENING
                self._reset_capture()
            raise
        except Exception as exc:  # keep pipeline alive on adapter failures
            self.last_error = str(exc)
            if gen == self._generation:
                self.state = VoiceState.LISTENING
                self._reset_capture()

    # ------------------------------------------------------------------ barge-in
    async def interrupt(self) -> None:
        await self._barge_in()

    async def _barge_in(self) -> None:
        self._generation += 1
        task, self._command_task = self._command_task, None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.state = VoiceState.LISTENING
        self._reset_capture()
        if self.on_interrupt is not None:
            r = self.on_interrupt()
            if inspect.isawaitable(r):
                await r

    # ------------------------------------------------------------------ helpers
    async def wait_for_state(self, state: VoiceState, timeout: float = 1.0) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while self.state is not state:
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.002)
        return True

    @property
    def is_busy(self) -> bool:
        return self._command_task is not None and not self._command_task.done()


def build_real_pipeline(
    on_command: CommandCallback,
    on_interrupt: InterruptCallback | None = None,
    *,
    asr: ASRAdapter | None = None,
    tts: TTSAdapter | None = None,
    fallback_to_fake: bool = True,
    locale: str = "zh-CN",
    **kwargs: Any,
) -> VoicePipeline:
    """Build a :class:`VoicePipeline` wired to real local ASR/TTS adapters.

    - TTS: :class:`AVSpeechTTS` (macOS ``say``, prefers zh_CN ``Tingting``).
    - ASR: :class:`AppleSpeechASR` (``thunder-voice`` Swift helper).
    - Explicitly injected ``asr``/``tts`` adapters always win (tests can inject
      fakes). When ``fallback_to_fake`` is true and a backend is unavailable
      (e.g. helper not built yet), falls back to ``FakeASR``/``FakeTTS`` so the
      pipeline can still be driven with text input / PTT.
    """
    if asr is None:
        candidate = AppleSpeechASR(locale=locale)
        if candidate.available() or not fallback_to_fake:
            asr = candidate
        else:
            asr = FakeASR()
    if tts is None:
        candidate_tts = AVSpeechTTS()
        if candidate_tts.available() or not fallback_to_fake:
            tts = candidate_tts
        else:
            tts = FakeTTS()
    return VoicePipeline(on_command, on_interrupt, asr=asr, tts=tts, **kwargs)
