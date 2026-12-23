"""Phase 3 · 真实桌面 Session 连续采集器（FIM Predictor 1.0）。

与旧 ``training/collect.py`` 的区别（旧文件保持不动）：
  * 固定按第二阶段设计输出到 ``raw/<session_id>/``：
    ``session.json`` / ``frames/000000.jpg`` / ``frames.jsonl`` / ``events.jsonl``；
  * 5 FPS 默认，JPEG 存盘（默认 quality 0.85），带 Unix 时间戳；
  * 支持隐私黑框（``privacy_exclude_rects``：像素坐标 [x0,y0,x1,y1]，采集时直接涂黑，
    不把敏感区域写入磁盘）；支持整段标记 ``privacy_sensitive`` 供构建器排除；
  * 可选按 ``event_interval`` 秒记录匿名化 UI 事件（app / bundle / 标题哈希 / 节点数 /
    是否有弹窗 / 窗口是否变化），不保存窗口正文；
  * ``--dry-run`` 使用确定性合成画面验证流程，不依赖 daemon、不截真实屏幕。

用法：
  python training/predictor/session_recorder.py --out-root training/data/predictor_raw \
      --app Finder --duration 20 --fps 5
  python training/predictor/session_recorder.py --out-root /tmp/raw --dry-run --duration 4
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
for _p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from collect import CollectorError, DaemonClient, find_daemon  # noqa: E402

DEFAULT_FPS = 5.0
DEFAULT_QUALITY = 0.85


def _dry_frame(seq: int, width: int = 320, height: int = 200) -> Image.Image:
    img = Image.new("RGB", (width, height), (236, 238, 244))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width, 28), fill=(52, 88, 170))
    draw.text((10, 8), f"AntWave/FIM dry-run session frame {seq:04d}", fill=(255, 255, 255))
    x = 20 + (seq * 17) % max(1, width - 120)
    y = 60 + (seq * 11) % max(1, height - 110)
    draw.rounded_rectangle((x, y, x + 90, y + 32), radius=6, fill=(70, 130, 240))
    draw.text((x + 12, y + 10), f"Button {seq}", fill=(255, 255, 255))
    draw.rectangle((16, height - 36, width - 16, height - 16), fill=(225, 228, 236))
    draw.text((24, height - 30), f"tick {seq}", fill=(60, 70, 90))
    return img


def apply_blackout(image: Image.Image, rects: list[tuple[int, int, int, int]] | None) -> Image.Image:
    """把敏感矩形涂黑（返回新图，不修改原图）。"""
    out = image.copy()
    if not rects:
        return out
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for rect in rects:
        if not rect or len(rect) < 4:
            continue
        x0, y0, x1, y1 = [int(v) for v in rect[:4]]
        x0, x1 = max(0, min(x0, x1)), min(w, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(h, max(y0, y1))
        if x1 > x0 and y1 > y0:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(0, 0, 0))
    return out


def normalize_rects(rects: list[list[int]] | list[tuple[int, int, int, int]] | None
                    ) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for r in rects or []:
        if isinstance(r, str):
            parts = [int(p.strip()) for p in r.replace("x", ",").split(",") if p.strip()]
        else:
            parts = [int(v) for v in r]
        if len(parts) >= 4:
            out.append((parts[0], parts[1], parts[2], parts[3]))
    return out


def summarize_ax(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    """只保留匿名化 UI 事件信息，不写入窗口标题/文本正文。"""
    snap = snapshot if isinstance(snapshot, dict) else {}
    elements = snap.get("elements") or []
    window_title = ""
    modal = loading = False
    focused_role = None
    for el in elements:
        if not isinstance(el, dict):
            continue
        role = str(el.get("role") or "")
        if role == "AXWindow" and not window_title:
            window_title = str(el.get("title") or "")
        if role in ("AXDialog", "AXSheet", "AXAlert"):
            modal = True
        if role in ("AXProgressIndicator", "AXBusyIndicator"):
            loading = True
        if el.get("focused") and focused_role is None:
            focused_role = role or None
    title_hash = hashlib.sha256(window_title.encode("utf-8")).hexdigest()[:12] if window_title else ""
    return {
        "app_name": snap.get("app_name"),
        "bundle_id": snap.get("bundle_id"),
        "window_title_hash": title_hash,
        "node_count": len(elements),
        "modal_present": modal,
        "loading_present": loading,
        "focused_role": focused_role,
    }


def _extract_image(result: dict[str, Any]) -> Image.Image:
    b64 = result.get("base64")
    if b64:
        data = base64.b64decode(b64)
    else:
        path = result.get("path")
        if not path:
            raise CollectorError("capture result missing both base64 and path")
        data = Path(path).read_bytes()
    return Image.open(io.BytesIO(data)).convert("RGB")


def record_session(
    out_root: str | Path,
    *,
    session_id: str | None = None,
    app_name: str = "unknown",
    fps: float = DEFAULT_FPS,
    duration_s: float = 10.0,
    frames: int | None = None,
    display: int = 0,
    jpeg_quality: float = DEFAULT_QUALITY,
    include_cursor: bool = False,
    daemon_bin: str | None = None,
    dry_run: bool = False,
    privacy_exclude_rects: list[list[int]] | None = None,
    privacy_sensitive: bool = False,
    event_interval_s: float = 1.0,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """录制一段 Session；返回 session.json 内容。拒绝覆盖已有非空目录。"""
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if frames is None:
        frames = max(1, int(round(fps * duration_s)))
    if frames < 1:
        raise ValueError("frames must be >= 1")
    if privacy_sensitive:
        # 敏感 Session：不抓屏、不落帧，只保留元数据供排除审计。
        frames = 0
    session_id = session_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{app_name}"
    out_dir = Path(out_root) / session_id
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing session dir: {out_dir}")
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rects = normalize_rects(privacy_exclude_rects)
    rects_list = [list(r) for r in rects]

    started_at = time.time()
    t0 = time.monotonic()
    frame_records: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    prev_window_hash: str | None = None
    prev_window_changed_at = -1.0
    events_path = out_dir / "events.jsonl"

    def _event(ts: float, kind: str, **fields: Any) -> None:
        rec = {"timestamp": round(ts, 6), "type": kind, **fields}
        events.append(rec)
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _event(started_at, "capture_started", app_name=app_name, fps=fps,
           privacy_masked=bool(rects), privacy_sensitive=privacy_sensitive,
           dry_run=dry_run)

    client: Any = None
    try:
        if not dry_run and not privacy_sensitive:
            binary = find_daemon(daemon_bin)
            if binary is None:
                raise CollectorError(
                    "native daemon `thunder-agentd` not found. Build it with "
                    "`swift build -c release -C native`, pass --daemon-bin, or use --dry-run.")
            client = DaemonClient(binary)
            client.start()
        period = 1.0 / fps
        next_t = time.monotonic()
        last_event_t = -1e9
        for seq in range(frames):
            if dry_run:
                ts = started_at + seq * period
                img = _dry_frame(seq)
                width, height = img.size
                mime = "image/jpeg"
            else:
                assert client is not None
                params: dict[str, Any] = {
                    "format": "jpeg",
                    "quality": jpeg_quality,
                    "include_cursor": include_cursor,
                    "display": display,
                }
                resp = client.request("capture", params, timeout=timeout)
                if not resp.get("ok"):
                    err = resp.get("error") or {}
                    raise CollectorError(
                        f"capture failed: {err.get('code', 'unknown')}: {err.get('message', '')}")
                result = resp.get("result") or {}
                img = _extract_image(result)
                ts = time.time()
                width = int(result.get("width") or img.width)
                height = int(result.get("height") or img.height)
                mime = str(result.get("mime") or "image/jpeg")

                if event_interval_s >= 0 and (ts - last_event_t) >= event_interval_s:
                    last_event_t = ts
                    try:
                        ax_resp = client.request("ax_snapshot",
                                                 {"max_nodes": 120, "max_depth": 6},
                                                 timeout=min(2.0, timeout))
                        if ax_resp.get("ok"):
                            info = summarize_ax(ax_resp.get("result") or {})
                            changed = (prev_window_hash is not None
                                       and info["window_title_hash"] != prev_window_hash)
                            if changed:
                                prev_window_changed_at = ts
                            prev_window_hash = info["window_title_hash"]
                            _event(ts, "ui_state", window_changed=changed, **info)
                    except Exception:  # noqa: BLE001 - AX is best-effort, never abort capture
                        pass

            if rects:
                img = apply_blackout(img, rects)
            rel = f"frames/{seq:06d}.jpg"
            img.save(out_dir / rel, format="JPEG", quality=int(round(jpeg_quality * 100)),
                     optimize=True)
            frame_records.append({
                "seq": seq,
                "file": rel,
                "timestamp": round(ts, 6),
                "width": img.width,
                "height": img.height,
                "privacy_masked": bool(rects),
            })
            if not dry_run:
                next_t += period
                sleep_for = next_t - time.monotonic()
                if sleep_for > 0:
                    time.sleep(sleep_for)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    ended_at = time.time()
    with (out_dir / "frames.jsonl").open("w", encoding="utf-8") as f:
        for rec in frame_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _event(ended_at, "capture_finished", captured_frames=len(frame_records),
           elapsed_seconds=round(ended_at - started_at, 3))

    session = {
        "schema_version": 1,
        "session_id": session_id,
        "app_name": app_name,
        "started_at": round(started_at, 6),
        "ended_at": round(ended_at, 6),
        "fps": fps,
        "requested_frames": frames,
        "captured_frames": len(frame_records),
        "width": frame_records[0]["width"] if frame_records else None,
        "height": frame_records[0]["height"] if frame_records else None,
        "format": "jpeg",
        "jpeg_quality": jpeg_quality,
        "display": display,
        "include_cursor": include_cursor,
        "mode": "dry_run" if dry_run else "daemon",
        "privacy_masked": bool(rects),
        "privacy_exclude_rects": rects_list,
        "privacy_sensitive": bool(privacy_sensitive),
        "frames_file": "frames.jsonl",
        "events_file": "events.jsonl",
        "note": "raw screen frames; labels are not human annotations (see builder step)",
    }
    (out_dir / "session.json").write_text(
        json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    return session


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record a raw desktop session for FIM Predictor 1.0")
    p.add_argument("--out-root", default=str(TRAINING_DIR / "data" / "predictor_raw"))
    p.add_argument("--session-id", default=None)
    p.add_argument("--app", dest="app_name", default="unknown")
    p.add_argument("--fps", type=float, default=DEFAULT_FPS)
    p.add_argument("--duration", dest="duration_s", type=float, default=10.0)
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--display", type=int, default=0)
    p.add_argument("--jpeg-quality", type=float, default=DEFAULT_QUALITY)
    p.add_argument("--include-cursor", action="store_true")
    p.add_argument("--daemon-bin", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--privacy-exclude-rect", action="append", default=[],
                   help="x0,y0,x1,y1 像素坐标，可重复；采集时直接涂黑")
    p.add_argument("--privacy-sensitive", action="store_true",
                   help="整段标记为敏感，仅保存元数据/不进入训练集（由构建器排除）")
    p.add_argument("--event-interval", type=float, default=1.0)
    p.add_argument("--timeout", type=float, default=10.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        sess = record_session(
            args.out_root, session_id=args.session_id, app_name=args.app_name,
            fps=args.fps, duration_s=args.duration_s, frames=args.frames,
            display=args.display, jpeg_quality=args.jpeg_quality,
            include_cursor=args.include_cursor, daemon_bin=args.daemon_bin,
            dry_run=args.dry_run, privacy_exclude_rects=args.privacy_exclude_rect,
            privacy_sensitive=args.privacy_sensitive,
            event_interval_s=args.event_interval, timeout=args.timeout,
        )
    except (CollectorError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(sess, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())