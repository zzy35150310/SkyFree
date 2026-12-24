"""按需 FIM（On-Demand Frame Intent Model）。

相对 ``ContinuousVideoStream``（后台线程 2fps 一直截屏 + 一直跑本地模型，长时间运行会很卡）：

  * **不常驻、不后台线程、不持续截屏**：只有调用方把「本次观察已经截好的那张图」递进来时才工作；
  * **一次只分析一小片区域**：先跟上一张缩略灰度图做一次很小的差分（约 160×100），
    取最大变化框 → 裁一块 128×128 小片 → 拼 8×64×64 时序 → 调一次 FIM；
    没有明显变化就直接跳过，连模型都不碰；
  * **模型懒加载**：第一次真正需要分析变化时才加载 checkpoint，空闲时零 CPU、零线程。

对外接口：
  ``OnDemandFIM.analyze(image, ax=None) -> dict | None``
  ``OnDemandVideoAdapter`` 实现 ``RealObserver`` 期望的 ``video.digest(strip_path=...)`` 接口，
  可直接替代 ContinuousVideoStream 传给 RealObserver。
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "training" / "checkpoints" / "fim.pt"

DIFF_WIDTH = 160          # 差分用缩略图宽度（只做小图灰度差，不跑模型）
PATCH_SIZE = 128          # FIM 输入大小
SEQ_SIZE = 64
HISTORY = 8               # temporal 需要的帧数
MIN_CHANGE_RATIO = 0.0006 # 变化像素占比阈值（160x100 里约 10 像素）
PIXEL_THRESHOLD = 14      # 灰度差阈值（0-255）
MAX_PATCH_SIDE = 176      # 小片最大边长（原图像素）；FIM 再缩到 128
CONTEXT = 1.7             # 裁剪框相对变化框的放大倍数（留一点上下文）

ROLE_TO_COMPONENT = {
    "AXButton": "button", "AXMenuButton": "button", "AXPopUpButton": "button",
    "AXCheckBox": "button", "AXRadioButton": "button", "AXDisclosureTriangle": "button",
    "AXTextField": "textfield", "AXTextArea": "textfield", "AXSecureTextField": "textfield",
    "AXComboBox": "textfield",
    "AXSearchField": "searchbox",
    "AXMenu": "menu", "AXMenuItem": "menu", "AXMenuBar": "menu", "AXMenuBarItem": "menu",
    "AXRow": "item", "AXCell": "item", "AXOutline": "item", "AXList": "item",
    "AXStaticText": "item", "AXTabGroup": "item", "AXTable": "item",
    "AXLink": "link",
    "AXDialog": "dialog", "AXSheet": "dialog", "AXAlert": "dialog",
    "AXImage": "canvas", "AXScrollArea": "canvas", "AXWebArea": "canvas", "AXGroup": "canvas",
}


def describe_region(region: list[float] | tuple[float, ...] | None) -> str:
    if not region or len(region) < 4:
        return "-"
    x0, y0, x1, y1 = [float(v) for v in region[:4]]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    horiz = "左" if cx < 0.34 else ("右" if cx > 0.66 else "中")
    vert = "上" if cy < 0.34 else ("下" if cy > 0.66 else "中")
    return "中央" if horiz == "中" and vert == "中" else f"{horiz}{vert}"


def ax_features_from_snapshot(snapshot: dict[str, Any] | None,
                              prev_snapshot: dict[str, Any] | None = None) -> np.ndarray:
    """把 daemon 的 ax_snapshot 粘成 FIM 训练时用的 48 维 AX 特征（做合理近似）。"""
    try:
        from synth import ax_to_features
    except Exception:  # pragma: no cover - runtime without training dir on sys.path
        try:
            import sys
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            if str(REPO_ROOT / "training") not in sys.path:
                sys.path.insert(0, str(REPO_ROOT / "training"))
            from synth import ax_to_features  # type: ignore
        except Exception:
            return np.zeros(48, dtype=np.float32)

    if not isinstance(snapshot, dict) or not snapshot:
        return np.zeros(48, dtype=np.float32)

    def _focused_text(snap: dict[str, Any] | None) -> str:
        for el in (snap or {}).get("elements") or []:
            if isinstance(el, dict) and el.get("focused"):
                return str(el.get("value") or el.get("title") or "")
        return ""

    elements = (snapshot or {}).get("elements") or []
    comps: list[str] = []
    focused = None
    text = ""
    modal = False
    loading = False
    menu_open = False
    selection = False
    for el in elements:
        if not isinstance(el, dict):
            continue
        role = str(el.get("role") or "")
        comp = ROLE_TO_COMPONENT.get(role)
        if comp:
            comps.append(comp)
        if el.get("focused"):
            focused = comp or "unknown"
            text = str(el.get("value") or el.get("title") or "")
        if role in ("AXDialog", "AXSheet", "AXAlert"):
            modal = True
        if role in ("AXProgressIndicator", "AXBusyIndicator"):
            loading = True
        if role in ("AXMenu", "AXMenuItem", "AXMenuBarItem"):
            menu_open = True
        if el.get("selected"):
            selection = True
    prev_text = _focused_text(prev_snapshot)
    ax = {
        "components": comps,
        "focused": focused,
        "text": text,
        "text_changed": bool(prev_snapshot is not None and text != "" and text != prev_text),
        "modal_present": modal,
        "loading_present": loading,
        "scroll_offset": 0.0,
        "selection_present": selection,
        "cursor": (0.0, 0.0),
        "n_nodes": len(elements),
        "backdrop_dim": modal,
        "focus_ring": bool(focused),
        "anim_phase": 0.0,
        "search_text": text if focused == "searchbox" else "",
        "menu_open": menu_open,
        "time_since_action": 0.0,
        "click_count": 0,
        "crop_box": (0, 0, PATCH_SIZE, PATCH_SIZE),
    }
    try:
        return ax_to_features(ax).astype(np.float32)
    except Exception:
        return np.zeros(48, dtype=np.float32)


class ScreenCaptureHook:
    """包装任意 screen backend：行为不变，只记住最近一次 capture 返回的图。"""

    def __init__(self, inner: Any):
        self._inner = inner
        self.image: Image.Image | None = None

    def capture(self, *args: Any, **kwargs: Any) -> Any:
        self.image = None
        img = self._inner.capture(*args, **kwargs)
        self.image = img
        return img

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class AXSnapshotHook:
    """包装 AX client：行为不变，只记住最近一次 ax_snapshot 的结果。"""

    def __init__(self, inner: Any):
        self._inner = inner
        self.snapshot: dict[str, Any] | None = None

    def request(self, method: str, *args: Any, **kwargs: Any) -> Any:
        res = self._inner.request(method, *args, **kwargs)
        if method == "ax_snapshot" and isinstance(res, dict):
            self.snapshot = res
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class OnDemandFIM:
    """按需运行的小模型：见模块 docstring。线程安全（单线程调用即可，无后台任务）。"""

    def __init__(
        self,
        fim: Any = None,
        checkpoint: str | Path | None = None,
        *,
        enabled: bool = True,
        diff_width: int = DIFF_WIDTH,
        patch_size: int = PATCH_SIZE,
        history: int = HISTORY,
        context: float = CONTEXT,
        min_change_ratio: float = MIN_CHANGE_RATIO,
        pixel_threshold: int = PIXEL_THRESHOLD,
        max_patch_side: int = MAX_PATCH_SIDE,
    ) -> None:
        self._fim = fim
        self._checkpoint = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        self.enabled = bool(enabled)
        self.source = "injected" if fim is not None else "lazy"
        self.diff_width = int(diff_width)
        self.patch_size = int(patch_size)
        self.history = max(1, int(history))
        self.context = float(context)
        self.min_change_ratio = float(min_change_ratio)
        self.pixel_threshold = int(pixel_threshold)
        self.max_patch_side = int(max_patch_side)
        self._thumbs: deque[Image.Image] = deque(maxlen=self.history)
        self._prev: np.ndarray | None = None
        self._prev_shape: tuple[int, int] | None = None
        self._last: dict[str, Any] | None = None
        self.load_error: str | None = None
        # 统计（便于测试/日志确认「按需」而非「常驻」）
        self.analyze_calls = 0
        self.infer_calls = 0
        self.skipped_no_change = 0
        self.loaded_at: float | None = None

    @property
    def model_loaded(self) -> bool:
        return self._fim is not None

    def _ensure_model(self) -> Any:
        if self._fim is not None:
            return self._fim
        if self.load_error is not None:
            return None
        try:
            try:
                from training.infer import load_fim  # type: ignore
            except Exception:
                import sys
                if str(REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(REPO_ROOT))
                from training.infer import load_fim  # type: ignore
            self._fim = load_fim(self._checkpoint, kind="checkpoint")
            self.source = str(self._checkpoint)
            self.loaded_at = time.time()
        except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash the task loop
            self.load_error = f"{type(exc).__name__}: {exc}"
            self._fim = None
        return self._fim

    def _thumb(self, image: Image.Image) -> Image.Image:
        g = image.convert("L")
        w, h = g.size
        nw = self.diff_width
        nh = max(8, int(round(h * (nw / float(max(1, w))))))
        return g.resize((nw, nh), Image.BILINEAR)

    def _find_change(self, prev: np.ndarray, cur: np.ndarray) -> dict[str, Any] | None:
        diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16))
        mask = diff > self.pixel_threshold
        ratio = float(mask.mean())
        if ratio < self.min_change_ratio:
            return None
        ys, xs = np.where(mask)
        th, tw = cur.shape
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        return {
            "x0": x0, "y0": y0, "x1": x1, "y1": y1, "ratio": ratio,
            "box": (x0 / float(tw), y0 / float(th), x1 / float(tw), y1 / float(th)),
        }

    def _patch_box(self, change: dict[str, Any], size: tuple[int, int]) -> tuple[int, int, int, int]:
        w, h = size
        assert self._prev_shape is not None
        th, tw = self._prev_shape
        bw = (change["x1"] - change["x0"]) / float(tw)
        bh = (change["y1"] - change["y0"]) / float(th)
        cx = ((change["x0"] + change["x1"]) / 2.0) / float(tw)
        cy = ((change["y0"] + change["y1"]) / 2.0) / float(th)
        side = max(bw * w, bh * h) * self.context
        side = max(56.0, min(float(self.max_patch_side), side, float(min(w, h))))
        x0 = int(round(cx * w - side / 2.0))
        y0 = int(round(cy * h - side / 2.0))
        x0 = max(0, min(int(w - side), x0))
        y0 = max(0, min(int(h - side), y0))
        return (x0, y0, int(round(x0 + side)), int(round(y0 + side)))

    def _temporal_stack(self, history_thumbs: list[Image.Image], box: tuple[int, int, int, int],
                        size: tuple[int, int], fallback: Image.Image) -> np.ndarray:
        w, h = size
        nx0, ny0, nx1, ny1 = box[0] / float(w), box[1] / float(h), box[2] / float(w), box[3] / float(h)
        src = list(history_thumbs[-self.history:])
        while len(src) < self.history:
            src = ([src[0]] if src else [fallback]) + src
        frames: list[np.ndarray] = []
        for th in src[-self.history:]:
            tw, thh = th.size
            cx0 = max(0, int(nx0 * tw))
            cy0 = max(0, int(ny0 * thh))
            cx1 = min(tw, max(cx0 + 2, int(np.ceil(nx1 * tw))))
            cy1 = min(thh, max(cy0 + 2, int(np.ceil(ny1 * thh))))
            crop = th.crop((cx0, cy0, cx1, cy1)).resize((SEQ_SIZE, SEQ_SIZE), Image.BILINEAR)
            frames.append(np.asarray(crop, dtype=np.uint8))
        return np.stack(frames, axis=0)

    def analyze(self, image: Image.Image | None, *, ax: Any = None) -> dict[str, Any] | None:
        """分析一张新截图：一次小差分 +（有变化时才）一次小片 FIM 推理。不截屏、不开线程。"""
        if not self.enabled or image is None:
            return None
        self.analyze_calls += 1
        if image.mode != "RGB":
            image = image.convert("RGB")
        thumb = self._thumb(image)
        cur = np.asarray(thumb, dtype=np.uint8)
        change = None
        if self._prev is not None and self._prev.shape == cur.shape:
            self._prev_shape = cur.shape
            change = self._find_change(self._prev, cur)
        else:
            self._prev_shape = cur.shape
        history_before = list(self._thumbs)
        self._thumbs.append(thumb)
        self._prev = cur
        if change is None:
            self.skipped_no_change += 1
            self._last = {
                "changed": False, "skipped": True, "ts": time.time(),
                "model_loaded": self.model_loaded,
            }
            return self._last

        box = self._patch_box(change, image.size)
        patch = image.crop(box).resize((self.patch_size, self.patch_size), Image.BILINEAR)
        temporal = self._temporal_stack(history_before, box, image.size, thumb)

        prediction: dict[str, Any] | None = None
        model = self._ensure_model()  # 懒加载：第一次真有变化才加载
        if model is not None:
            try:
                if ax is None:
                    ax = np.zeros(48, dtype=np.float32)
                self.infer_calls += 1
                prediction = model.predict(patch, temporal=temporal, ax=ax)
            except Exception as exc:  # noqa: BLE001
                self.load_error = f"predict: {type(exc).__name__}: {exc}"
        self._last = {
            "changed": True, "skipped": False, "ts": time.time(),
            "change_ratio": round(float(change["ratio"]), 4),
            "region": [round(float(v), 3) for v in change["box"]],
            "crop_box": list(box),
            "patch_size": self.patch_size,
            "prediction": prediction,
            "source": self.source,
            "model_loaded": self.model_loaded,
        }
        return self._last

    def close(self) -> None:
        self._thumbs.clear()
        self._prev = None
        self._last = None


class OnDemandVideoAdapter:
    """实现 RealObserver 期望的 ``video.digest(strip_path=...)`` 接口（按需版）。

    RealObserver 每次 observe 都是「先 capture 截图 → 再拿 AX 快照 → 最后调 video.digest()」。
    这里直接在 digest() 里对刚截好的那张图做一次 OnDemandFIM.analyze，不额外截屏、不出抽帧条图。
    """

    def __init__(
        self,
        fim: OnDemandFIM,
        image_provider: Callable[[], Image.Image | None],
        ax_provider: Callable[[], dict[str, Any] | None] | None = None,
        predictor: Any = None,
    ) -> None:
        self.fim = fim
        self._image_provider = image_provider
        self._ax_provider = ax_provider
        self.predictor = predictor
        self._prev_snapshot: dict[str, Any] | None = None
        self.last_result: dict[str, Any] | None = None
        self.digest_calls = 0

    def digest(self, strip_path: Path | str | None = None) -> dict[str, Any]:
        from runtime.fim_runtime_api import (  # lazy: keep this module import light
            build_unified_payload,
            format_future_prediction,
            sanitize_future_for_prompt,
        )

        self.digest_calls += 1
        image = self._image_provider()
        if image is None:
            return {
                "summary": "按需 FIM：本次没有截图，跳过分析",
                "frames": 0, "changes": 0, "duration_s": 0.0, "timeline": [],
                "last_intent": "idle", "strip_path": None, "on_demand": True, "fim": None,
                "future": None, "unified": build_unified_payload(None, None),
            }
        snap = self._ax_provider() if self._ax_provider is not None else None
        ax_vec = ax_features_from_snapshot(snap, self._prev_snapshot)
        self._prev_snapshot = snap
        future: dict[str, Any] | None = None
        if self.predictor is not None:
            try:
                future = self.predictor.observe(image)
            except Exception as exc:  # noqa: BLE001 - future prediction is best-effort context
                future = {"error": f"{type(exc).__name__}: {exc}"}
            future = sanitize_future_for_prompt(future)
        future_line = format_future_prediction(future) if future is not None else ""
        res = self.fim.analyze(image, ax=ax_vec)
        self.last_result = res
        if not res or not res.get("changed"):
            summary = "按需 FIM：画面无明显变化（跳过模型推理，后台无任何常驻采样）"
            if future_line:
                summary = f"{summary}；{future_line}"
            return {
                "summary": summary,
                "frames": 0, "changes": 0, "duration_s": 0.0, "timeline": [],
                "last_intent": "idle", "strip_path": None, "on_demand": True,
                "fim": res, "future": future,
                "unified": build_unified_payload(res, future),
            }
        region_cn = describe_region(res.get("region"))
        ratio_pct = float(res.get("change_ratio", 0.0)) * 100.0
        pred = res.get("prediction")
        if pred:
            summary = (
                f"按需 FIM（只在观察时分析变化小片 {res.get('patch_size')}×{res.get('patch_size')}，"
                f"区域 {region_cn}，覆盖 {ratio_pct:.1f}%）："
                f"change={pred.get('change_type')} component={pred.get('component')} "
                f"intent={pred.get('intent')} conf={float(pred.get('confidence', 0.0)):.2f}"
            )
            timeline = [{
                "t": 0.0, "change": res.get("change_ratio", 0.0),
                "intent": pred.get("intent"), "region": region_cn,
                "regions": [res.get("region")],
            }]
            last_intent = pred.get("intent")
        else:
            err = self.fim.load_error or "未加载"
            summary = (
                f"按需 FIM：检测到局部变化（区域 {region_cn}，覆盖 {ratio_pct:.1f}%），"
                f"但本地模型不可用（{err}）"
            )
            timeline = []
            last_intent = "unknown"
        if future_line:
            summary = f"{summary}；{future_line}"
        return {
            "summary": summary, "frames": 1, "changes": 1, "duration_s": 0.0,
            "timeline": timeline, "last_intent": last_intent, "strip_path": None,
            "on_demand": True, "fim": res, "future": future,
            "unified": build_unified_payload(res, future),
        }

    def close(self) -> None:
        self.fim.close()
        if self.predictor is not None:
            try:
                self.predictor.close()
            except Exception:
                pass


__all__ = [
    "OnDemandFIM",
    "OnDemandVideoAdapter",
    "ScreenCaptureHook",
    "AXSnapshotHook",
    "ax_features_from_snapshot",
    "describe_region",
    "DEFAULT_CHECKPOINT",
]
