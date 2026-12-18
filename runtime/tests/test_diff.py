import threading
import time

from runtime.diff import (
    FrameMailbox,
    GrayFrame,
    diff_frames,
    dhash,
    grid_mse,
    hamming,
)


def make_frame(w=160, h=90, value=0):
    return GrayFrame(w, h, bytes([value]) * (w * h))


def paint(frame: GrayFrame, x0, y0, x1, y1, value=255):
    buf = bytearray(frame.data)
    for y in range(y0, y1):
        for x in range(x0, x1):
            buf[y * frame.width + x] = value
    return GrayFrame(frame.width, frame.height, bytes(buf))


def test_dhash_same_and_changed():
    a = make_frame()
    b = paint(a, 0, 0, 80, 90)
    assert dhash(a) == dhash(a)
    assert hamming(dhash(a), dhash(a)) == 0
    assert hamming(dhash(a), dhash(b)) > 0


def test_grid_mse_identical_is_zero_and_localized():
    a = make_frame(160, 90)
    b = paint(a, 0, 0, 10, 10)
    tiles = grid_mse(a, b, cols=16, rows=9)
    assert len(tiles) == 144
    assert all(t.mse == 0 for t in tiles if not (t.col == 0 and t.row == 0))
    assert next(t for t in tiles if t.col == 0 and t.row == 0).mse > 0


def test_diff_frames_identical_no_change():
    a = make_frame()
    res = diff_frames(a, a)
    assert not res.changed
    assert res.regions == ()
    assert res.tiles == ()
    assert res.dhash_hamming == 0


def test_diff_frames_detects_region_with_padding():
    a = make_frame(160, 90)
    # tile grid is 10x10 px per tile; change exactly tile (4,3) interior
    b = paint(a, 40, 30, 50, 40)
    res = diff_frames(a, b, padding=2)
    assert res.changed
    assert len(res.regions) == 1
    r = res.regions[0]
    assert (r.x, r.y, r.w, r.h) == (38, 28, 14, 14)
    assert r.tile_count == 1


def test_diff_frames_merges_near_regions_and_filters_small():
    a = make_frame(160, 90)
    b = paint(a, 20, 20, 30, 30)
    b = paint(b, 30, 20, 40, 30)  # adjacent tile, gap 0 <= merge_gap
    res = diff_frames(a, b, padding=0, merge_gap=1, min_area=1)
    assert len(res.regions) == 1
    assert res.regions[0].tile_count == 2
    assert (res.regions[0].x, res.regions[0].w) == (20, 20)

    # tiny region filtered out by min_area
    res2 = diff_frames(a, b, padding=0, min_area=10_000)
    assert not res2.changed


def test_diff_frames_dhash_skip_and_size_mismatch():
    a = make_frame()
    b = paint(a, 0, 0, 10, 10)
    res = diff_frames(a, b, dhash_skip_threshold=64)
    assert not res.changed
    try:
        diff_frames(a, make_frame(80, 45))
    except ValueError:
        pass
    else:
        raise AssertionError("expected size mismatch error")


def test_frame_mailbox_keeps_latest_only():
    mb = FrameMailbox()
    assert mb.latest() is None
    mb.publish("f1")
    mb.publish("f2")
    mb.publish("f3")
    seq, frame = mb.latest()
    assert seq == 3 and frame == "f3"
    assert mb.wait_for_new(after_seq=3, timeout=0.02) is None


def test_frame_mailbox_wait_for_new_returns_latest():
    mb = FrameMailbox()
    mb.publish("old")
    out = {}

    def producer():
        time.sleep(0.03)
        mb.publish("a")
        mb.publish("b")

    t = threading.Thread(target=producer)
    t.start()
    res = mb.wait_for_new(after_seq=1, timeout=1.0)
    t.join()
    out["res"] = res
    assert out["res"] is not None
    assert out["res"][0] == 3
    assert out["res"][1] == "b"
