"""SkyFree FIM 统一接口（FIM v2 当前感知 + FIM Predictor 1.0 未来预测，影子模式）。

设计目标（任务书阶段七）：
  * FIM v2（``runtime.fim_ondemand.OnDemandFIM``）继续只负责**当前界面变化**；
  * FIM Predictor 1.0（``runtime.fim_predictor_v1.V1PredictorRuntime``）只负责**未来 1 秒预测**；
  * 两个模型相互独立、各自懒加载；Predictor 关闭或加载失败不影响 FIM v2；
  * 通过统一 payload（``schema=skyfree.fim.unified.v1``）把两者结果交给上层；
  * **预测结果没有执行权限**：只包含参考字段，不包含任何 actions/execute 字段；
    真正要执行的桌面动作仍必须经过 ``PolicyEngine`` / Guardian 安全审核；
  * 仅影子模式（Shadow Mode）：只观察和预测，不控制鼠标键盘。

本模块不做截屏、不直接执行动作，也不修改 ``RealLoop`` 的安控流程。
"""
from __future__ import annotations

import inspect
from typing import Any

from runtime.fim_predictor_v1 import ARCH_V1, ARCH_V1_MOTION, format_future_v1

UNIFIED_SCHEMA = "skyfree.fim.unified.v1"
PREDICTOR_AUTHORITY = "observe_only"

# 预测结果中如果被塞入这些键，会在进入 prompt/输出前被剥离。
_FORBIDDEN_ACTION_KEYS = frozenset({
    "actions", "action", "execute", "exec", "shell", "command",
    "click", "key", "type", "open_app", "ax_press", "ax_set_value",
    "mouse", "keyboard", "hotkey", "drag", "scroll_to",
})
# format_future_v1 / 旧原型 format_future 生成预测文本时的起始标记。
_FUTURE_PREDICTION_MARKERS = ("预测1s后：", "未来预测不可用（")
_PREDICTION_TEXT_KEYS = frozenset({"summary", "video_summary", "video_timeline"})


def _strip_forbidden(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_forbidden(v)
            for k, v in value.items()
            if str(k).lower() not in _FORBIDDEN_ACTION_KEYS
        }
    if isinstance(value, list):
        return [_strip_forbidden(v) for v in value]
    return value


def strip_future_prediction_from_summary(text: Any) -> Any:
    """移除摘要中由 FIM Predictor 拼接的未来预测文本（P1-3 规划器隔离）。

    Predictor 1.0 只读影子结果不能混入规划器可见的当前画面摘要；预测/错误
    应保留在独立的 ``future`` 字段或影子日志中。非字符串原样返回。
    """
    if not isinstance(text, str) or not text:
        return text
    cut = len(text)
    for marker in _FUTURE_PREDICTION_MARKERS:
        idx = text.find(marker)
        if idx != -1 and idx < cut:
            cut = idx
    if cut == len(text):
        return text
    return text[:cut].rstrip(" ；;，,。")


def strip_future_prediction_from_context(value: Any) -> Any:
    """递归清理规划器上下文（含历史视频摘要）中的未来预测文本，不修改入参。"""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if str(k) in _PREDICTION_TEXT_KEYS and isinstance(v, str):
                cleaned[k] = strip_future_prediction_from_summary(v)
            else:
                cleaned[k] = strip_future_prediction_from_context(v)
        return cleaned
    if isinstance(value, list):
        return [strip_future_prediction_from_context(v) for v in value]
    return value


def shadow_safety_block() -> dict[str, Any]:
    """统一的影子模式安全声明。"""
    return {
        "shadow_mode": True,
        "predictor_authority": PREDICTOR_AUTHORITY,
        "predictor_may_execute": False,
        "requires_policy_review": True,
        "bypass_allowed": False,
        "note": (
            "FIM Predictor 只提供未来界面变化参考，不产生可执行动作；"
            "任何鼠标/键盘/文件/命令操作仍必须通过 PolicyEngine/Guardian 安全审核。"
        ),
    }


def predictor_may_execute() -> bool:
    """固定返回 False：影子模式下的 Predictor 永远没有执行权限。"""
    return False


def predictor_suggested_actions(_prediction: Any = None) -> list[Any]:
    """固定返回空列表：预测结果不能被转换成待执行动作。"""
    return []


def sanitize_future_for_prompt(future: dict[str, Any] | None) -> dict[str, Any] | None:
    """清理预测结果：剥离任何形似动作的键，并强制加上只读/影子标记。"""
    if not isinstance(future, dict):
        return future
    clean = _strip_forbidden(future)
    clean["shadow_mode"] = True
    clean["authority"] = PREDICTOR_AUTHORITY
    clean["may_execute"] = False
    clean["requires_policy_review"] = True
    return clean


def build_unified_payload(
    current_result: dict[str, Any] | None,
    future_result: dict[str, Any] | None,
    *,
    current_model: str = "fim_v2",
    future_model: str = "fim_predictor_1.1-250k",
) -> dict[str, Any]:
    """把当前感知与未来预测合并成统一结构；预测只作只读参考。"""
    future_clean = sanitize_future_for_prompt(future_result)
    future_available = bool(future_clean) and not future_clean.get("error")
    return {
        "schema": UNIFIED_SCHEMA,
        "mode": "shadow",
        "shadow_mode": True,
        "current": {
            "model": current_model,
            "enabled": current_result is not None,
            "result": current_result,
        },
        "future": {
            "model": future_model,
            "enabled": future_result is not None,
            "available": future_available,
            "result": future_clean,
        },
        "safety": shadow_safety_block(),
    }


def format_future_prediction(future: dict[str, Any] | None) -> str:
    """兼容 v1 与旧原型预测结果的单行中文摘要。"""
    if not future:
        return ""
    if isinstance(future, dict) and (
        future.get("arch") in (ARCH_V1, ARCH_V1_MOTION) or "state_feature_names" in future
    ):
        return format_future_v1(future)
    if isinstance(future, dict) and future.get("error"):
        return f"未来预测不可用（{future['error']}）"
    try:
        from runtime.fim_predictor_runtime import format_future  # legacy proto
        return format_future(future)
    except Exception:  # pragma: no cover
        return str(future)


class FIMRuntime:
    """FIM v2 + FIM Predictor 的统一入口（可选、影子模式、失败不影响当前感知）。"""

    def __init__(self, current: Any = None, predictor: Any = None) -> None:
        self.current = current
        self.predictor = predictor

    def analyze(self, image: Any, *, ax: Any = None, ts: float | None = None) -> dict[str, Any]:
        current_result: dict[str, Any] | None = None
        if self.current is not None and image is not None:
            try:
                current_result = self.current.analyze(image, ax=ax)
            except Exception as exc:  # noqa: BLE001 - current FIM failure is reported, not fatal
                current_result = {"error": f"{type(exc).__name__}: {exc}"}
        future_result: dict[str, Any] | None = None
        if self.predictor is not None and image is not None:
            try:
                params = inspect.signature(self.predictor.observe).parameters
                if "ts" in params:
                    future_result = self.predictor.observe(image, ts=ts)
                else:
                    future_result = self.predictor.observe(image)
            except Exception as exc:  # noqa: BLE001 - predictor is best-effort reference
                future_result = {"error": f"{type(exc).__name__}: {exc}"}
        return build_unified_payload(current_result, future_result)

    # 语义别名，便于调用方按“观察”理解
    def observe(self, image: Any, *, ax: Any = None, ts: float | None = None) -> dict[str, Any]:
        return self.analyze(image, ax=ax, ts=ts)

    def close(self) -> None:
        for obj in (self.predictor, self.current):
            if obj is None:
                continue
            try:
                obj.close()
            except Exception:
                pass


__all__ = [
    "FIMRuntime",
    "PREDICTOR_AUTHORITY",
    "UNIFIED_SCHEMA",
    "build_unified_payload",
    "format_future_prediction",
    "predictor_may_execute",
    "predictor_suggested_actions",
    "sanitize_future_for_prompt",
    "shadow_safety_block",
    "strip_future_prediction_from_context",
    "strip_future_prediction_from_summary",
]