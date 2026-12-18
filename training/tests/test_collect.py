import json
import subprocess
import sys
from pathlib import Path

import pytest

import collect
from collect import CollectorError, collect as run_collect, main

TRAINING_DIR = Path(__file__).resolve().parent.parent


def test_collect_dry_run_writes_frames_and_pending(tmp_path):
    out = tmp_path / "session"
    manifest = run_collect(out, fps=24, duration=1, frames=4, dry_run=True)
    assert manifest["mode"] == "dry_run"
    assert manifest["captured_frames"] == 4
    frames = sorted((out / "frames").glob("frame_*.png"))
    assert len(frames) == 4
    pending = (out / "labels_pending.jsonl").read_text(encoding="utf-8").strip().splitlines()
    records = [json.loads(l) for l in pending]
    assert len(records) == 4
    for i, r in enumerate(records):
        assert r["seq"] == i
        assert r["status"] == "pending"
        assert r["labels"] is None
        assert (out / r["frame"]).exists()
        assert r["width"] == 320 and r["height"] == 200
    m = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert m["captured_frames"] == 4


def test_collect_cli_dry_run(tmp_path):
    out = tmp_path / "cli"
    rc = main(["--out", str(out), "--dry-run", "--frames", "2", "--fps", "24"])
    assert rc == 0
    assert (out / "labels_pending.jsonl").exists()
    assert len(list((out / "frames").glob("*"))) == 2


def test_collect_missing_daemon_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "find_daemon", lambda explicit=None: None)
    with pytest.raises(CollectorError) as ei:
        run_collect(tmp_path / "x", frames=2, dry_run=False)
    msg = str(ei.value)
    assert "thunder-agentd" in msg and "--dry-run" in msg

    monkeypatch.setattr(collect, "find_daemon", lambda explicit=None: None)
    rc = main(["--out", str(tmp_path / "y"), "--frames", "2"])
    assert rc == 2


def test_collect_cli_subprocess_missing_daemon_error(tmp_path):
    out = tmp_path / "sub"
    env = {"PATH": "/usr/bin:/bin", "THUNDER_AGENTD_BIN": ""}
    proc = subprocess.run(
        [sys.executable, str(TRAINING_DIR / "collect.py"), "--out", str(out),
         "--frames", "1", "--daemon-bin", str(tmp_path / "nope")],
        capture_output=True, text=True, env=env, cwd=str(TRAINING_DIR),
    )
    # Either the repo binary exists (rc=0) or we get a clear error (rc=2)
    if proc.returncode != 0:
        assert proc.returncode == 2
        assert "thunder-agentd" in proc.stderr
        assert "--dry-run" in proc.stderr
