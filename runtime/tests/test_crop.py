from PIL import Image

from runtime.crop import SceneCanvas, crop_regions
from runtime.diff import GrayFrame, Region, diff_frames, to_gray


def solid_image(w, h, color):
    return Image.new("RGB", (w, h), color)


def test_crop_regions_clips_and_pads():
    img = solid_image(100, 100, (0, 0, 0))
    img.paste((255, 0, 0), (80, 80, 100, 100))
    patches = crop_regions(img, [Region(80, 80, 20, 20)], padding=5)
    assert len(patches) == 1
    p = patches[0]
    assert (p.region.x, p.region.y, p.region.w, p.region.h) == (75, 75, 25, 25)
    assert p.image.size == (25, 25)
    assert p.image.getpixel((10, 10)) == (255, 0, 0)
    assert len(p.to_png()) > 0


def test_scene_canvas_only_updates_changed_regions():
    base = solid_image(160, 90, (10, 10, 10))
    canvas = SceneCanvas(160, 90, background=(10, 10, 10))
    assert canvas.image.tobytes() == base.tobytes()

    changed = base.copy()
    changed.paste((200, 30, 30), (40, 30, 70, 60))
    diff = diff_frames(to_gray(base), to_gray(changed))
    assert diff.changed and diff.regions

    patches = canvas.update(changed, diff.regions)
    assert len(patches) == len(diff.regions)
    assert canvas.patch_count == len(patches)
    assert canvas.updated_pixels == sum(r.area for r in diff.regions)
    assert canvas.updated_pixels < 160 * 90
    # Canvas matches source after patching changed regions.
    assert canvas.image.tobytes() == changed.tobytes()
    assert canvas.gray() == to_gray(changed)


def test_scene_canvas_rejects_size_mismatch():
    canvas = SceneCanvas(10, 10)
    try:
        canvas.update(solid_image(20, 20, (0, 0, 0)), [])
    except ValueError:
        pass
    else:
        raise AssertionError("expected size mismatch")


def test_crop_accepts_grayframe():
    gf = GrayFrame(4, 4, bytes([255] * 16))
    patches = crop_regions(gf, [Region(0, 0, 4, 4)])
    assert patches[0].image.size == (4, 4)
    assert patches[0].image.getpixel((0, 0)) == (255, 255, 255)
