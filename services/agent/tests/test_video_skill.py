import subprocess
from pathlib import Path

import pytest

from services.agent.skills import registry
from services.agent.skills import video_extra as vx
from services.agent.skills import video_pipeline as vp


def _make_video(path: Path, seconds: int = 3) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x240:rate=15",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True,
    )
    return path


def test_skill_registry_discovers_video_editor():
    skills = registry.discover_skills()
    names = [s.name for s in skills]
    assert "video-editor" in names
    skill = registry.find_skill("把桌面最新视频剪成前 5 秒")
    assert skill is not None and skill.name == "video-editor"
    assert "trim" in skill.body
    assert "video-editor" in skill.to_prompt()


def test_extra_ops_crop_rotate_flip_mute(tmp_path):
    src = _make_video(tmp_path / "a.mp4")
    out_crop = vx.run_extra_op("crop", [str(src)], str(tmp_path / "crop.mp4"), {"width": 160, "height": 120})
    assert Path(out_crop).is_file() and Path(out_crop).stat().st_size > 0
    out_rot = vx.run_extra_op("rotate", [str(src)], str(tmp_path / "rot.mp4"), {"degrees": 90})
    assert Path(out_rot).is_file()
    out_flip = vx.run_extra_op("flip", [str(src)], str(tmp_path / "flip.mp4"), {"axis": "h"})
    assert Path(out_flip).is_file()
    out_mute = vx.run_extra_op("mute", [str(src)], str(tmp_path / "mute.mp4"), {})
    assert Path(out_mute).is_file()


def test_llm_plan_validator_and_execute_chaining(tmp_path):
    src = _make_video(tmp_path / "a.mp4", seconds=2)
    plan = vp._validate_plan(
        {
            "summary": "裁剪再压缩",
            "steps": [
                {"op": "trim", "params": {"start": 0, "end": 1}},
                {"op": "compress", "params": {"crf": 30}},
            ],
        },
        str(src),
    )
    result = vp.execute_plan(plan, base_input=str(src))
    assert Path(result["output"]).is_file()
    assert len(result["outputs"]) == 2
    assert result["outputs"][0] != result["outputs"][1]


def test_invalid_llm_plan_rejected(tmp_path):
    with pytest.raises(ValueError):
        vp._validate_plan({"steps": [{"op": "delete_everything"}]}, "/tmp/x.mp4")
    with pytest.raises(ValueError):
        vp._validate_plan({"steps": []}, "/tmp/x.mp4")


def test_smart_task_uses_injected_llm_plan(tmp_path):
    src = _make_video(tmp_path / "b.mp4", seconds=2)
    llm_plan = {
        "summary": "裁成前 1 秒",
        "steps": [{"op": "trim", "params": {"start": 0, "end": 1}}],
    }
    result = vp.execute_video_task_smart(f"把 {src} 剪成前 1 秒", use_llm=False, llm_plan=llm_plan)
    assert result is not None and result["ok"] is True
    assert result["source"] == "llm"
    assert result["skill"] == "video-editor"
    assert Path(result["output"]).is_file()


def test_smart_task_rule_fallback(tmp_path):
    src = _make_video(tmp_path / "c.mp4", seconds=2)
    result = vp.execute_video_task_smart(f"把 {src} 剪成前 1 秒", use_llm=False)
    assert result is not None and result["ok"] is True
    assert result["source"] == "rule"
