import asyncio

import pytest

from services.agent.voice import (
    EnergyVAD,
    FakeASR,
    FakeTTS,
    InputMode,
    KeywordMatcher,
    SentenceChunker,
    VADConfig,
    VoicePipeline,
    VoiceState,
    split_sentences,
)
from services.agent.voice.asr import AppleSpeechASR, ASRError
from services.agent.voice.tts import CosyVoiceTTS

LOUD = [0.5] * 160
QUIET = [0.0] * 160


def run(coro):
    return asyncio.run(coro)


async def wait_done(pipeline, timeout=1.0):
    for _ in range(int(timeout / 0.005)):
        if not pipeline.is_busy:
            return True
        await asyncio.sleep(0.005)
    return False


def make_vad_config(silence_ms=300):
    return VADConfig(
        frame_ms=20,
        energy_threshold=0.02,
        speech_start_ms=60,
        silence_ms=silence_ms,
        min_speech_ms=100,
    )


# ---------------------------------------------------------------- state machine
def test_state_machine_flow():
    async def main():
        gate = asyncio.Event()
        commands = []

        async def on_command(text):
            commands.append(text)
            await gate.wait()
            return "好的。马上执行。"

        tts = FakeTTS(delay_s=0.02)
        p = VoicePipeline(on_command, tts=tts, vad_config=make_vad_config())
        assert p.state is VoiceState.IDLE
        await p.start()
        assert p.state is VoiceState.LISTENING

        await p.handle_transcript("打开设置")
        assert p.state is VoiceState.THINKING
        await asyncio.sleep(0)
        assert commands == ["打开设置"]

        gate.set()
        assert await p.wait_for_state(VoiceState.SPEAKING)
        assert await wait_done(p)
        assert p.state is VoiceState.LISTENING
        assert tts.spoken == ["好的。", "马上执行。"]

        await p.stop()
        assert p.state is VoiceState.IDLE

    run(main())


# ---------------------------------------------------------------- VAD endpointing
@pytest.mark.parametrize("silence_ms", [300, 500])
def test_energy_vad_endpoint(silence_ms):
    vad = EnergyVAD(make_vad_config(silence_ms))
    events = []
    for _ in range(3):  # 60ms voiced -> speech_start
        events += vad.feed(LOUD)
    assert [e.type for e in events] == ["speech_start"]
    assert events[0].at_ms == 60
    assert vad.is_speech

    for _ in range(10):  # 200ms more speech
        assert vad.feed(LOUD) == []

    silence_frames = silence_ms // 20
    end_events = []
    for _ in range(silence_frames):
        end_events += vad.feed(QUIET)
    assert [e.type for e in end_events] == ["speech_end"]
    assert end_events[0].at_ms == 60 + 200 + silence_ms
    assert end_events[0].speech_ms == 260
    assert not vad.is_speech


def test_energy_vad_ignores_short_noise():
    vad = EnergyVAD(make_vad_config(300))
    assert vad.feed(LOUD) == []
    assert vad.feed(QUIET) == []
    assert vad.feed(LOUD) == []
    assert vad.feed(QUIET) == []
    assert not vad.is_speech


def test_pipeline_vad_end_to_end():
    async def main():
        asr = FakeASR(["SkyFree，打开设置"])
        tts = FakeTTS()
        seen = []

        async def on_command(text):
            seen.append(text)
            return "已完成。"

        p = VoicePipeline(
            on_command,
            asr=asr,
            tts=tts,
            mode=InputMode.WAKE_WORD,
            vad_config=make_vad_config(300),
        )
        await p.start()
        for _ in range(8):
            await p.feed_audio(LOUD)
        assert p.state is VoiceState.LISTENING
        for _ in range(15):
            await p.feed_audio(QUIET)
        assert await wait_done(p)
        assert seen == ["打开设置"]
        assert asr.calls and len(asr.calls[0]) > 0
        assert tts.spoken == ["已完成。"]
        assert p.state is VoiceState.LISTENING

    run(main())


# ---------------------------------------------------------------- barge-in
def test_barge_in_cancels_tts_by_voice():
    async def main():
        interrupted = []
        tts = FakeTTS(delay_s=0.2)
        p = VoicePipeline(
            lambda text: "第一句话。第二句话。第三句话。",
            on_interrupt=lambda: interrupted.append(True),
            tts=tts,
            vad_config=make_vad_config(300),
        )
        await p.start()
        await p.handle_transcript("讲个长故事")
        assert await p.wait_for_state(VoiceState.SPEAKING)
        await asyncio.sleep(0.01)
        assert tts.spoken == ["第一句话。"]

        # user starts speaking -> speech_start triggers barge-in
        events = []
        for _ in range(3):
            events += await p.feed_audio(LOUD)
        assert any(e.type == "speech_start" for e in events)
        assert p.state is VoiceState.LISTENING
        assert interrupted == [True]
        assert tts.cancelled == 1
        assert tts.spoken == ["第一句话。"]  # remaining sentences not spoken
        await asyncio.sleep(0.05)
        assert tts.spoken == ["第一句话。"]

    run(main())


def test_barge_in_cancels_tts_by_interrupt_text():
    async def main():
        interrupted = []
        tts = FakeTTS(delay_s=0.2)
        p = VoicePipeline(
            lambda text: "第一句。第二句。",
            on_interrupt=lambda: interrupted.append(True),
            tts=tts,
            vad_config=make_vad_config(300),
        )
        await p.start()
        await p.handle_transcript("开始")
        assert await p.wait_for_state(VoiceState.SPEAKING)
        await asyncio.sleep(0.01)
        await p.handle_transcript("停")
        assert p.state is VoiceState.LISTENING
        assert interrupted == [True]
        assert tts.cancelled == 1
        assert p.is_busy is False

    run(main())


# ---------------------------------------------------------------- TTS splitting
def test_split_sentences_chinese_and_english():
    text = "你好。今天天气不错！要出门吗？OK. Let's go."
    assert split_sentences(text) == [
        "你好。",
        "今天天气不错！",
        "要出门吗？",
        "OK.",
        "Let's go.",
    ]
    assert split_sentences("   ") == []
    long = "这是一句非常长的话，" * 8 + "结束。"
    parts = split_sentences(long, max_chars=20)
    assert all(len(p) <= 20 for p in parts)
    assert "".join(parts) == long


def test_sentence_chunker_streaming():
    chunker = SentenceChunker()
    assert chunker.feed("你好") == []
    assert chunker.feed("，今天") == []
    assert chunker.feed("天气不错。要") == ["你好，今天天气不错。"]
    assert chunker.feed("出门吗？") == ["要出门吗？"]
    assert chunker.flush() == []
    assert SentenceChunker().feed("无标点尾巴") == []
    c2 = SentenceChunker()
    c2.feed("无标点尾巴")
    assert c2.flush() == ["无标点尾巴"]


# ---------------------------------------------------------------- wake words
def test_keyword_matcher_wake_and_interrupt():
    m = KeywordMatcher()
    r = m.match("小飞，打开设置")
    assert r.kind == "wake" and r.keyword == "小飞" and r.remainder == "打开设置"
    r = m.match("SkyFree 暂停")
    assert r.kind == "wake" and r.remainder == "暂停"
    assert m.match("暂停").kind == "interrupt"
    assert m.match("停").kind == "interrupt"
    assert not m.match("打开设置").matched


def test_pipeline_requires_wake_word_in_wake_mode():
    async def main():
        seen = []
        p = VoicePipeline(
            lambda text: seen.append(text) or "好的。",
            tts=FakeTTS(),
            mode=InputMode.WAKE_WORD,
            vad_config=make_vad_config(300),
        )
        await p.start()
        await p.handle_transcript("打开设置")  # no wake word -> ignored
        assert seen == []
        assert p.state is VoiceState.LISTENING

        await p.handle_transcript("小飞，打开设置")
        assert await wait_done(p)
        assert seen == ["打开设置"]

        await p.handle_transcript("SkyFree")
        assert seen == ["打开设置"]  # wake only, no command yet
        assert p.state is VoiceState.LISTENING

    run(main())


# ---------------------------------------------------------------- PTT
def test_push_to_talk_flow():
    async def main():
        asr = FakeASR(["帮我把窗口最小化"])
        tts = FakeTTS()
        seen = []

        async def on_command(text):
            seen.append(text)
            return "已最小化。"

        p = VoicePipeline(
            on_command,
            asr=asr,
            tts=tts,
            mode=InputMode.PTT,
            vad_config=make_vad_config(300),
        )
        await p.start()
        await p.push_to_talk_start()
        assert p.state is VoiceState.LISTENING
        for _ in range(5):
            await p.feed_audio(LOUD)
        assert asr.calls == []  # not transcribed until release
        await p.push_to_talk_end()
        assert await wait_done(p)
        assert seen == ["帮我把窗口最小化"]
        assert asr.calls and len(asr.calls[0]) == 5 * len(LOUD)
        assert tts.spoken == ["已最小化。"]
        assert p.state is VoiceState.LISTENING

    run(main())


def test_push_to_talk_barge_in_and_empty_transcript():
    async def main():
        asr = FakeASR(["", "新指令"])
        interrupted = []
        tts = FakeTTS(delay_s=0.2)
        seen = []
        p = VoicePipeline(
            lambda text: seen.append(text) or "长回复一。长回复二。",
            on_interrupt=lambda: interrupted.append(True),
            asr=asr,
            tts=tts,
            mode=InputMode.PTT,
            vad_config=make_vad_config(300),
        )
        await p.start()
        await p.push_to_talk_start()
        await p.feed_audio(LOUD)
        await p.push_to_talk_end()  # empty transcript -> stays listening
        assert p.state is VoiceState.LISTENING
        assert seen == []

        await p.handle_transcript("开始")  # PTT mode: no wake word needed
        assert await p.wait_for_state(VoiceState.SPEAKING)
        await asyncio.sleep(0.01)

        await p.push_to_talk_start()  # interrupts ongoing speech
        assert interrupted == [True]
        assert tts.cancelled == 1
        assert p.state is VoiceState.LISTENING
        await p.feed_audio(LOUD)
        await p.push_to_talk_end()
        assert await wait_done(p)
        assert seen == ["开始", "新指令"]

    run(main())


# ---------------------------------------------------------------- optional adapters
def test_optional_adapters_fail_lazily_with_clear_error():
    # Construction must not import optional deps.
    apple = AppleSpeechASR()
    cosy = CosyVoiceTTS()
    with pytest.raises(ASRError):
        apple.transcribe([0.0])
    with pytest.raises(RuntimeError):
        run(cosy.stream("你好").__anext__())
