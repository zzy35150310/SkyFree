"""Real-screen capture collector skeleton for FIM.

Spawns the native `thunder-agentd` daemon and sends newline-delimited JSON
`capture` requests over stdin/stdout at the requested fps, saving frames and
producing a `labels_pending.jsonl` manifest for later teacher/human labeling.

Protocol (native/Sources/ThunderCore/Protocol.swift):
  request:  {"id": 1, "type": "capture", "params": {"display": 1, "format": "png", "path": "..."}}
  response: {"id": 1, "ok": true, "result": {"path": "...", "mime": "image/png", "width": ..., "height": ...}}

Usage:
  python collect.py --out data/real/session_001 --fps 24 --duration 5 --display 1
  python collect.py --out data/real/dry --dry-run --frames 5   # no daemon required
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

TRAINING_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAINING_DIR.parent
DEFAULT_DAEMON_CANDIDATES = [
    REPO_ROOT / "native" / ".build" / "release" / "thunder-agentd",
    REPO_ROOT / "native" / ".build" / "debug" / "thunder-agentd",
]


class CollectorError(RuntimeError):
    pass


def find_daemon(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        return None
    candidates: list[str | Path] = []
    env_bin = os.environ.get("THUNDER_AGENTD_BIN")
    if env_bin:
        candidates.append(env_bin)
    candidates.extend(DEFAULT_DAEMON_CANDIDATES)
    which = shutil.which("thunder-agentd")
    if which:
        candidates.append(which)
    for c in candidates:
        p = Path(c).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


class DaemonClient:
    """Minimal JSONL RPC client over a subprocess' stdin/stdout."""

    def __init__(self, binary: Path):
        self.binary = binary
        self.proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def start(self) -> None:
        try:
            self.proc = subprocess.Popen(
                [str(self.binary)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as e:
            raise CollectorError(f"failed to launch thunder-agentd ({self.binary}): {e}") from e

    def request(self, req_type: str, params: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise CollectorError("daemon is not running")
        rid = self._next_id
        self._next_id += 1
        line = json.dumps({"id": rid, "type": req_type, "params": params}, ensure_ascii=False)
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError as e:
            raise CollectorError("thunder-agentd closed stdin unexpectedly") from e
        # Read lines until we get the matching response (skip async events)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            resp_line = self.proc.stdout.readline()
            if resp_line == "":
                stderr = ""
                if self.proc.stderr is not None:
                    try:
                        stderr = self.proc.stderr.read()
                    except Exception:
                        stderr = ""
                raise CollectorError(
                    f"thunder-agentd exited before responding (rc={self.proc.poll()}); stderr: {stderr.strip()[:400]}")
            try:
                msg = json.loads(resp_line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "event":
                continue
            if msg.get("id") == rid:
                return msg
        raise CollectorError(f"timed out waiting for {req_type} response after {timeout}s")

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write(json.dumps({"id": 0, "type": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()
        self.proc = None


def _dry_run_frame(seq: int, width: int = 320, height: int = 200) -> Image.Image:
    img = Image.new("RGB", (width, height), (236, 238, 244))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width, 28), fill=(52, 88, 170))
    draw.text((10, 8), f"dry-run capture frame {seq}", fill=(255, 255, 255))
    x = 20 + (seq * 17) % max(1, width - 120)
    y = 60 + (seq * 11) % max(1, height - 110)
    draw.rounded_rectangle((x, y, x + 90, y + 32), radius=6, fill=(70, 130, 240))
    draw.text((x + 12, y + 10), f"Button {seq}", fill=(255, 255, 255))
    return img


def _write_pending(records: list[dict[str, Any]], out_path: Path) -> None:
    pending = out_path / "labels_pending.jsonl"
    with pending.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def collect(out_dir: str | Path, fps: float = 24.0, duration: float = 5.0,
            frames: int | None = None, display: int | None = 1,
            image_format: str = "png", jpeg_quality: float = 0.85,
            include_cursor: bool = False, daemon_bin: str | None = None,
            dry_run: bool = False, timeout: float = 10.0) -> dict[str, Any]:
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if image_format not in ("png", "jpeg"):
        raise ValueError("format must be png or jpeg")
    out_path = Path(out_dir)
    frames_dir = out_path / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if image_format == "jpeg" else "png"

    n_frames = frames if frames is not None else max(1, int(round(fps * duration)))
    started = time.time()
    records: list[dict[str, Any]] = []
    mode = "dry_run" if dry_run else "daemon"

    if dry_run:
        for seq in range(n_frames):
            rel = f"frames/frame_{seq:06d}.{ext}"
            img = _dry_run_frame(seq)
            img.save(out_path / rel, format="JPEG" if image_format == "jpeg" else "PNG")
            records.append({
                "id": f"frame_{seq:06d}",
                "seq": seq,
                "frame": rel,
                "timestamp": round(time.time(), 6),
                "width": img.width,
                "height": img.height,
                "split": "train",
                "labels": None,
                "status": "pending",
                "meta": {"source": "real", "mode": "dry_run", "fps": fps},
            })
    else:
        binary = find_daemon(daemon_bin)
        if binary is None:
            raise CollectorError(
                "native daemon `thunder-agentd` not found. Build it with "
                "`swift build -c release` in native/ (or pass --daemon-bin / set "
                "THUNDER_AGENTD_BIN), or use --dry-run to validate the pipeline "
                "without capturing the screen.")
        client = DaemonClient(binary)
        client.start()
        try:
            period = 1.0 / fps
            next_t = time.monotonic()
            for seq in range(n_frames):
                rel = f"frames/frame_{seq:06d}.{ext}"
                abs_path = (out_path / rel).resolve()
                params: dict[str, Any] = {
                    "format": image_format,
                    "path": str(abs_path),
                    "include_cursor": include_cursor,
                    "quality": jpeg_quality,
                }
                if display is not None:
                    params["display"] = display
                resp = client.request("capture", params, timeout=timeout)
                if not resp.get("ok"):
                    err = resp.get("error") or {}
                    raise CollectorError(
                        f"capture failed: {err.get('code', 'unknown')}: {err.get('message', '')}")
                result = resp.get("result") or {}
                saved = Path(result.get("path") or abs_path)
                if not saved.exists() and result.get("base64"):
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_bytes(base64.b64decode(result["base64"]))
                if not saved.exists():
                    raise CollectorError(f"daemon reported capture but file missing: {saved}")
                try:
                    rel = str(saved.resolve().relative_to(out_path.resolve()))
                except ValueError:
                    rel = str(saved)
                records.append({
                    "id": f"frame_{seq:06d}",
                    "seq": seq,
                    "frame": rel,
                    "timestamp": round(time.time(), 6),
                    "width": result.get("width"),
                    "height": result.get("height"),
                    "split": "train",
                    "labels": None,
                    "status": "pending",
                    "meta": {"source": "real", "mode": "daemon", "fps": fps,
                             "display": display, "mime": result.get("mime")},
                })
                next_t += period
                sleep_for = next_t - time.monotonic()
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            client.close()

    _write_pending(records, out_path)
    manifest = {
        "version": 1,
        "mode": mode,
        "fps": fps,
        "duration": duration,
        "requested_frames": n_frames,
        "captured_frames": len(records),
        "format": image_format,
        "display": display,
        "include_cursor": include_cursor,
        "started_at": started,
        "elapsed_seconds": round(time.time() - started, 3),
        "labels_pending": "labels_pending.jsonl",
        "note": "labels are null; fill via rules + teacher model + human spot check (see docs/fim.md)",
    }
    (out_path / "capture_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capture real UI frames for FIM labeling")
    p.add_argument("--out", default=str(TRAINING_DIR / "data" / "real" / "session"))
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--frames", type=int, default=None, help="override frame count (fps*duration)")
    p.add_argument("--display", type=int, default=1)
    p.add_argument("--format", dest="image_format", default="png", choices=["png", "jpeg"])
    p.add_argument("--jpeg-quality", type=float, default=0.85)
    p.add_argument("--include-cursor", action="store_true")
    p.add_argument("--daemon-bin", default=None)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--dry-run", action="store_true",
                   help="generate placeholder frames without a native daemon")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = collect(
            args.out, fps=args.fps, duration=args.duration, frames=args.frames,
            display=args.display, image_format=args.image_format,
            jpeg_quality=args.jpeg_quality, include_cursor=args.include_cursor,
            daemon_bin=args.daemon_bin, dry_run=args.dry_run, timeout=args.timeout,
        )
    except CollectorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({k: manifest[k] for k in
                      ("mode", "captured_frames", "elapsed_seconds", "labels_pending")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
