"""Real-screen capture -> frame diff -> FIM intent pipeline.

Captures two frames from a screen backend (default: native ``thunder-agentd``),
saves them as PNG, runs ``runtime.diff.diff_frames`` to locate changed regions,
then predicts intent with ``training/infer.py`` (checkpoint if available,
otherwise ``FIMStub``).  Returns a JSON-serializable report.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.diff import diff_frames  # noqa: E402

try:  # pragma: no cover - import path depends on caller
    from infer import DEFAULT_CHECKPOINT, FIMError, FIMStub, load_fim
except Exception:  # pragma: no cover
    from training.infer import DEFAULT_CHECKPOINT, FIMError, FIMStub, load_fim

DEFAULT_OUT_DIR = REPO_ROOT / "logs" / "realscreen"


class RealscreenError(RuntimeError):
    """Raised when the real-screen pipeline cannot complete."""


def load_fim_or_stub(
    checkpoint: str | Path | None = None,
    *,
    stub: bool = False,
    kind: str = "auto",
) -> tuple[Any, str]:
    """Return ``(predictor, source_label)``, falling back to ``FIMStub``."""
    if stub:
        return FIMStub(), "stub (requested)"
    ckpt = Path(checkpoint) if checkpoint is not None else DEFAULT_CHECKPOINT
    if not ckpt.exists():
        return FIMStub(), f"stub (checkpoint not found: {ckpt})"
    try:
        return load_fim(ckpt, kind=kind), str(ckpt)
    except Exception as exc:
        return FIMStub(), f"stub (checkpoint unavailable: {exc})"


def _backend_name(backend: Any) -> str:
    return type(backend).__name__


def _crop_box(regions: list[dict[str, Any]], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Choose the largest changed region (x, y, w, h), or the full frame."""
    if not regions:
        return (0, 0, size[0], size[1])
    best = max(regions, key=lambda r: int(r.get("w", 0)) * int(r.get("h", 0)))
    return (int(best["x"]), int(best["y"]), int(best["w"]), int(best["h"]))


def capture_frames(
    backend: Any,
    *,
    frames: int = 2,
    interval_s: float = 0.25,
    out_dir: Path | None = None,
) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    """Capture ``frames`` screenshots, optionally saving each to ``out_dir``."""
    if frames < 1:
        raise ValueError("frames must be >= 1")
    images: list[Image.Image] = []
    meta: list[dict[str, Any]] = []
    for i in range(frames):
        if i > 0 and interval_s > 0:
            time.sleep(interval_s)
        try:
            image = backend.capture()
        except Exception as exc:
            raise RealscreenError(f"screen capture failed on frame {i}: {exc}") from exc
        if not isinstance(image, Image.Image):
            raise RealscreenError(
                f"backend returned unsupported frame type: {type(image)!r}"
            )
        image = image.convert("RGB")
        images.append(image)
        record: dict[str, Any] = {
            "index": i,
            "width": image.width,
            "height": image.height,
            "path": None,
        }
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"frame_{i}.png"
            image.save(path)
            record["path"] = str(path)
        meta.append(record)
    return images, meta


def run_pipeline(
    *,
    backend: Any = None,
    frames: int = 2,
    interval_s: float = 0.25,
    out_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
    fim: Any = None,
    stub: bool = False,
    save: bool = True,
    binary: str | Path | None = None,
    display: int = 0,
) -> dict[str, Any]:
    """Run capture -> diff -> FIM and return a JSON-serializable report."""
    started = time.perf_counter()
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR

    own_backend = backend is None
    if backend is None:
        from services.agent.adapters.macos import MacOSScreenBackend

        backend = MacOSScreenBackend(binary=binary, display=display)

    timings: dict[str, float] = {}
    try:
        t0 = time.perf_counter()
        images, frame_meta = capture_frames(
            backend,
            frames=max(2, int(frames)),
            interval_s=interval_s,
            out_dir=target_dir if save else None,
        )
        timings["capture_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        try:
            diff = diff_frames(images[0], images[1])
        except Exception as exc:
            raise RealscreenError(f"frame diff failed: {exc}") from exc
        timings["diff_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        regions = [r.to_dict() for r in diff.regions]
        crop = _crop_box(regions, images[-1].size)
        crop_image = images[-1].crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]))

        if fim is None:
            fim, fim_source = load_fim_or_stub(checkpoint, stub=stub)
        else:
            fim_source = getattr(fim, "source", type(fim).__name__)

        t0 = time.perf_counter()
        try:
            fim_result = fim.predict(crop_image)
        except Exception as exc:
            raise RealscreenError(f"FIM prediction failed: {exc}") from exc
        timings["fim_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        timings["total_ms"] = round((time.perf_counter() - started) * 1000, 3)

        report: dict[str, Any] = {
            "ok": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": _backend_name(backend),
            "frames": frame_meta,
            "diff": {
                "changed": diff.changed,
                "dhash_hamming": diff.dhash_hamming,
                "tile_count": len(diff.tiles),
                "regions": regions,
            },
            "fim": {
                "source": fim_source,
                "crop_box": {"x": crop[0], "y": crop[1], "w": crop[2], "h": crop[3]},
                "result": fim_result,
            },
            "timings_ms": timings,
        }
        if save:
            target_dir.mkdir(parents=True, exist_ok=True)
            report["out_dir"] = str(target_dir)
        return report
    finally:
        if own_backend:
            try:
                backend.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Real-screen capture -> diff -> FIM report")
    parser.add_argument("--display", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--binary", default=None)
    args = parser.parse_args(argv)
    report = run_pipeline(
        interval_s=args.interval,
        out_dir=args.out_dir,
        checkpoint=args.checkpoint,
        stub=args.stub,
        binary=args.binary,
        display=args.display,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "DEFAULT_OUT_DIR",
    "RealscreenError",
    "capture_frames",
    "load_fim_or_stub",
    "main",
    "run_pipeline",
]

if __name__ == "__main__":
    raise SystemExit(main())
