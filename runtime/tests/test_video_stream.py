import time

from PIL import Image, ImageDraw

from runtime.video_stream import (
    ContinuousVideoStream,
    FrameSample,
    LocalIntentTagger,
    build_video_strip,
    summarize_samples,
)


class ScriptedScreen:
    """Fake screen backend: returns successive frames from a generator."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.i = 0

    def capture(self, **kwargs):
        img = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return img.copy()


def _frame(color=(30, 30, 30), spot=None, size=(320, 180)):
    img = Image.new("RGB", size, color)
    if spot:
        d = ImageDraw.Draw(img)
        x, y, w, h, c = spot
        d.rectangle([x, y, x + w, y + h], fill=c)
    return img


def test_local_intent_tagger_vocab():
    tagger = LocalIntentTagger()
    assert tagger.tag(change=0.0, regions=(), prev_change=0.0, had_prev=True) == "idle"
    assert tagger.tag(change=0.8, regions=((0, 0, 1, 1),), prev_change=0.0, had_prev=True) == "scene_change"
    assert tagger.tag(change=0.2, regions=((0.0, 0.4, 0.9, 0.2),), prev_change=0.0, had_prev=True) == "scroll"
    assert tagger.tag(change=0.01, regions=((0.5, 0.5, 0.05, 0.05),), prev_change=0.0, had_prev=True) == "click"


def test_continuous_video_stream_captures_changes_and_builds_strip(tmp_path):
    frames = [_frame() for _ in range(4)]
    frames += [_frame(spot=(180, 120, 30, 30, (240, 240, 240))) for _ in range(3)]
    frames += [_frame(spot=(20, 20, 260, 140, (90, 160, 250))) for _ in range(4)]
    stream = ContinuousVideoStream(ScriptedScreen(frames), fps=25.0, window_s=5.0, thumb_width=80)
    stream.start()
    try:
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(stream.samples()) < 8:
            time.sleep(0.05)
        strip_path = tmp_path / "strip.png"
        digest = stream.digest(strip_path=strip_path)
    finally:
        stream.stop()
    assert digest["frames"] >= 6
    assert digest["changes"] >= 1
    assert digest["keyframes"] >= 1
    assert "连续视频" in digest["summary"]
    assert digest["strip_path"] == str(strip_path)
    assert strip_path.is_file()
    assert Image.open(strip_path).size[0] > 80


def test_summarize_samples_and_strip_multiframe():
    now = time.monotonic()
    thumbs = [_frame(spot=(10 * i, 20, 12, 12, (255, 255, 255)), size=(64, 36)) for i in range(5)]
    samples = [
        FrameSample(seq=i, t=now - 4.0 + i, thumb=thumbs[i], change=0.0 if i == 0 else 0.12,
                    hamming=4, regions=((0.1 * i, 0.5, 0.1, 0.1),), intent="idle" if i == 0 else "click",
                    is_keyframe=(i == 3))
        for i in range(5)
    ]
    summary = summarize_samples(samples, now=now, fps=1.5)
    assert summary["frames"] == 5
    assert summary["changes"] == 4
    assert summary["keyframes"] == 1
    assert len(summary["timeline"]) >= 1
    assert "click" in summary["summary"]
    sheet = build_video_strip(samples, max_frames=4, cols=2)
    assert sheet is not None
    assert sheet.size[0] > sheet.size[1] or sheet.size[1] > 0


def test_digest_empty_stream_is_safe(tmp_path):
    stream = ContinuousVideoStream(ScriptedScreen([_frame()]), fps=5.0)
    digest = stream.digest(strip_path=tmp_path / "none.png")
    assert digest["frames"] == 0
    assert "暂无画面样本" in digest["summary"]
    assert digest["strip_path"] is None