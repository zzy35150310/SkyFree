"""FIM Predictor 1.0 · 阶段四模型设计（A/B 两个候选架构共用一个轻量时序主干）。

输入（与任务书/阶段二一致）：
  * history: (B, 8, 64, 64) float32 归一化灰度历史帧（[-1, 1]）；
  * dt: 可选 (B,) 预测时间间隔（秒），缺省 1.0；
  * ui_state: 可选 (B, ui_dim) 结构化 UI 状态特征，缺省全 0（不依赖未来 AX 信息，避免标签泄漏）。

共用主干：
  FrameEncoder（共享 2D CNN，逐帧）→ 拼接 dt/ui 上下文 → GRU(64) → Fusion(80)。

两个候选：
  A. VisualFeatureFIMPredictor：Future State Head 直接预测 16×16 未来灰度视觉特征（tanh，[-1,1]）。
  B. StructuredFIMPredictor：Future State Head 预测 8 维结构化 UI 变化状态（sigmoid，[0,1]）。

共同输出头：change_type(9) / component(9) / intent(8) / time(softplus) / time_log_sigma /
confidence_logit，以及由 predict() 计算的置信度与不确定性标记。

注意：本文件只是阶段四架构实现；任何指标都必须等阶段五在明确数据来源（synthetic /
weak_label / human）上训练后才有意义，本文件不宣称任何准确率。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from synth import CHANGE_TYPES, COMPONENTS, INTENTS  # noqa: E402

NUM_CHANGE = len(CHANGE_TYPES)
NUM_COMPONENT = len(COMPONENTS)
NUM_INTENT = len(INTENTS)
SEQ_LEN = 8
SEQ_SIZE = 64
VISUAL_SIZE = 16
STRUCTURED_DIM = 8
UI_DIM = 48
DEFAULT_UNCERTAINTY_THRESHOLD = 0.55

STATE_FEATURE_NAMES = (
    "changed_ratio",      # |future-current| 超阈值像素占比
    "mean_abs_diff",      # 平均绝对灰度差（0..1）
    "bright_ratio",       # 明显变亮像素占比
    "dark_ratio",         # 明显变暗像素占比
    "brightness_delta",   # 平均亮度变化映射到 [0,1]，0.5 为不变
    "contrast_delta",     # 对比度(std)变化映射到 [0,1]，0.5 为不变
    "layout_shift",       # 4×4 粗块中发生变化的块占比
    "center_change",      # 中心区域平均绝对灰度差
)

ARCH_STRUCTURED = "fim_predictor_1.0_structured_gru"
ARCH_VISUAL = "fim_predictor_1.0_visual_gru"
# 修复阶段 2：在原结构化 GRU 上显式加入帧间运动/指针轨迹特征，默认架构保持不变。
ARCH_STRUCTURED_MOTION = "fim_predictor_1.0_structured_gru_motion"
MOTION_FEATURE_DIM = 46
MOTION_EMB_DIM = 16

# 容量阶梯（均为 motion 变体，保持外部输入/输出契约不变）：
# 目标参数量约为 100K / 250K / 500K；实际参数量由测试锁定。
MOTION_CAPACITY_PRESETS: dict[str, dict[str, Any]] = {
    "motion_100k": {
        "enc_channels": (24, 48, 64),
        "hidden": 88,
        "fusion_dim": 88,
        "motion_dim": 16,
    },
    "motion_250k": {
        "enc_channels": (32, 64, 96),
        "hidden": 160,
        "fusion_dim": 160,
        "motion_dim": 24,
    },
    "motion_500k": {
        "enc_channels": (40, 80, 128),
        "hidden": 244,
        "fusion_dim": 244,
        "motion_dim": 32,
    },
}

# 对外模型矩阵：Nano / Flash / Pro / Ultra；Pro-250K 是当前首选训练候选。
MODEL_LINEUP: dict[str, dict[str, Any]] = {
    "nano": {
        "title": "FIM Predictor 1.1 Nano 58K",
        "variant": "motion",
        "params": 58405,
        "recommended": False,
    },
    "flash": {
        "title": "FIM Predictor 1.1 Flash 100K",
        "variant": "motion_100k",
        "params": 101901,
        "recommended": False,
    },
    "pro": {
        "title": "FIM Predictor 1.1 Pro 250K",
        "variant": "motion_250k",
        "params": 251453,
        "recommended": True,
    },
    "ultra": {
        "title": "FIM Predictor 1.1 Ultra 500K",
        "variant": "motion_500k",
        "params": 498517,
        "recommended": False,
    },
}
PREFERRED_TIER = "pro"
PREFERRED_VARIANT = str(MODEL_LINEUP[PREFERRED_TIER]["variant"])



class _FIMPredictorBase(nn.Module):
    """A/B 共用的轻量时序主干与事件/时间/置信度头。"""

    arch = "base"

    def __init__(
        self,
        ui_dim: int = UI_DIM,
        hidden: int = 64,
        context_dim: int = 24,
        dropout: float = 0.1,
        enc_channels: tuple[int, int, int] = (16, 32, 48),
        fusion_dim: int = 80,
    ) -> None:
        super().__init__()
        self.ui_dim = int(ui_dim)
        self.hidden = int(hidden)
        self.context_dim = int(context_dim)
        self.dropout_rate = float(dropout)
        self.enc_channels = tuple(int(c) for c in enc_channels)
        self.fusion_dim = int(fusion_dim)
        if len(self.enc_channels) != 3 or any(c <= 0 for c in self.enc_channels):
            raise ValueError(f"enc_channels must be 3 positive ints, got {enc_channels!r}")
        if self.fusion_dim <= 0:
            raise ValueError(f"fusion_dim must be positive, got {fusion_dim!r}")
        if self.context_dim < 9:
            raise ValueError("context_dim must be >= 9 (8 dt + at least 1 ui)")
        dt_dim = 8
        ui_emb_dim = self.context_dim - dt_dim
        c1, c2, c3 = self.enc_channels
        self.frame_feat_dim = int(c3)

        self.frame_encoder = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=2, padding=1, bias=False),   # 32
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),  # 16
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False),  # 8
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),                                           # c3
        )
        self.dt_encoder = nn.Sequential(nn.Linear(1, dt_dim), nn.ReLU(inplace=True))
        self.ui_encoder = nn.Sequential(
            nn.Linear(self.ui_dim, ui_emb_dim), nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=self.frame_feat_dim + self.context_dim,
            hidden_size=self.hidden,
            num_layers=1,
            batch_first=True,
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden + self.context_dim, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
        )
        self.change_head = nn.Linear(self.fusion_dim, NUM_CHANGE)
        self.component_head = nn.Linear(self.fusion_dim, NUM_COMPONENT)
        self.intent_head = nn.Linear(self.fusion_dim, NUM_INTENT)
        self.time_head = nn.Linear(self.fusion_dim, 1)
        self.time_log_sigma_head = nn.Linear(self.fusion_dim, 1)
        self.confidence_head = nn.Linear(self.fusion_dim, 1)

    def _check_inputs(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None,
        ui_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if history.ndim == 3:
            history = history.unsqueeze(0)
        if history.ndim != 4:
            raise ValueError(
                f"history must be (B,{SEQ_LEN},{SEQ_SIZE},{SEQ_SIZE}), got {tuple(history.shape)}"
            )
        b, t, h, w = history.shape
        if (t, h, w) != (SEQ_LEN, SEQ_SIZE, SEQ_SIZE):
            raise ValueError(
                f"history must be (B,{SEQ_LEN},{SEQ_SIZE},{SEQ_SIZE}), got {tuple(history.shape)}"
            )
        if dt is None:
            dt_t = torch.ones(b, 1, device=history.device, dtype=history.dtype)
        else:
            dt_t = dt.to(device=history.device, dtype=history.dtype)
            if dt_t.ndim == 0:
                dt_t = dt_t.expand(b).unsqueeze(-1)
            elif dt_t.ndim == 1:
                if dt_t.shape[0] != b:
                    raise ValueError(f"dt batch mismatch: {dt_t.shape[0]} vs {b}")
                dt_t = dt_t.unsqueeze(-1)
            elif dt_t.ndim == 2 and dt_t.shape == (b, 1):
                pass
            else:
                raise ValueError(f"dt must be scalar/(B,)/(B,1), got {tuple(dt_t.shape)}")
        if ui_state is None:
            ui_t = torch.zeros(b, self.ui_dim, device=history.device, dtype=history.dtype)
        else:
            ui_t = ui_state.to(device=history.device, dtype=history.dtype)
            if ui_t.ndim == 1:
                ui_t = ui_t.unsqueeze(0)
            if ui_t.shape != (b, self.ui_dim):
                raise ValueError(
                    f"ui_state must be (B,{self.ui_dim}), got {tuple(ui_t.shape)}"
                )
        return history, dt_t, ui_t

    def encode(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        history, dt_t, ui_t = self._check_inputs(history, dt, ui_state)
        b, t, _, _ = history.shape
        frames = history.reshape(b * t, 1, SEQ_SIZE, SEQ_SIZE)
        emb = self.frame_encoder(frames).view(b, t, self.frame_feat_dim)
        ctx = torch.cat([self.dt_encoder(dt_t), self.ui_encoder(ui_t)], dim=1)
        ctx_seq = ctx.unsqueeze(1).expand(b, t, self.context_dim)
        seq_out, _ = self.gru(torch.cat([emb, ctx_seq], dim=2))
        last = seq_out[:, -1]
        return self.fusion(torch.cat([last, ctx], dim=1))

    def _event_outputs(
        self, z: torch.Tensor, time_context: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        time_z = z if time_context is None else torch.cat([z, time_context], dim=1)
        time_raw = F.softplus(self.time_head(time_z)).squeeze(-1)
        time_sigma = F.softplus(self.time_log_sigma_head(time_z)).squeeze(-1).clamp(0.02, 5.0)
        return {
            "change_type": self.change_head(z),
            "component": self.component_head(z),
            "intent": self.intent_head(z),
            "time": time_raw,
            "time_log_sigma": self.time_log_sigma_head(time_z).squeeze(-1),
            "time_sigma": time_sigma,
            "confidence_logit": self.confidence_head(z).squeeze(-1),
        }

    def forward(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def predict(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
        *,
        uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(history, dt=dt, ui_state=ui_state)
        un = compute_uncertainty(
            out["change_type"], out["component"], out["intent"],
            out["time"], out["time_sigma"], out["confidence_logit"],
            threshold=uncertainty_threshold,
        )
        res: dict[str, torch.Tensor] = {
            "future_state": out["future_state"],
            "time_to_change": out["time"],
            "time_sigma": out["time_sigma"],
            "confidence": un["confidence"],
            "confidence_logit": out["confidence_logit"],
            "uncertainty_score": un["uncertainty_score"],
            "uncertainty_flag": un["uncertainty_flag"],
            "event_entropy": un["event_entropy"],
        }
        for key in ("change_type", "component", "intent"):
            p = torch.softmax(out[key], dim=-1)
            res[key] = p.argmax(dim=-1)
            res[f"{key}_probs"] = p
            res[f"{key}_logits"] = out[key]
        return res


class StructuredFIMPredictor(_FIMPredictorBase):
    """方案 B（选定）：Future State Head 预测 8 维结构化 UI 变化状态。"""

    arch = ARCH_STRUCTURED

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.state_head = nn.Linear(self.fusion_dim, STRUCTURED_DIM)

    def forward(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.encode(history, dt=dt, ui_state=ui_state)
        out = self._event_outputs(z)
        out["future_state"] = torch.sigmoid(self.state_head(z))
        return out


class MotionStructuredFIMPredictor(StructuredFIMPredictor):
    """修复阶段 2：显式帧间运动/指针轨迹特征 + 结构化 GRU。

    背景：阶段 1 的 56K 模型把每帧经 CNN 全局池化成 48 维，微小指针位移被平均掉，
    时间头预测塌缩为常数。本变体从 8 帧历史中直接计算帧差质心、速度与相对画面中心
    的径向运动等 46 维低层运动特征，经 16 维小 MLP 注入融合层；不改变外部输入契约，
    仍只接收 history/dt/ui_state，因此 ONNX 与运行时接口不变。
    """

    arch = ARCH_STRUCTURED_MOTION

    def __init__(self, *args: Any, motion_dim: int = MOTION_EMB_DIM, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.motion_dim = int(motion_dim)
        if self.motion_dim <= 0:
            raise ValueError(f"motion_dim must be positive, got {motion_dim!r}")
        self.motion_encoder = nn.Sequential(
            nn.Linear(MOTION_FEATURE_DIM, self.motion_dim),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Linear(
                self.hidden + self.context_dim + self.motion_dim,
                self.fusion_dim,
            ),
            nn.LayerNorm(self.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
        )
        # 时间头直接接收运动特征，避免融合向量把细粒度时间信号稀释掉。
        self.time_head = nn.Linear(self.fusion_dim + self.motion_dim, 1)
        self.time_log_sigma_head = nn.Linear(self.fusion_dim + self.motion_dim, 1)
        coords = torch.linspace(-1.0, 1.0, SEQ_SIZE)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("motion_grid_x", gx.reshape(-1), persistent=False)
        self.register_buffer("motion_grid_y", gy.reshape(-1), persistent=False)

    def _motion_features(self, history: torch.Tensor) -> torch.Tensor:
        diff = (history[:, 1:] - history[:, :-1]).abs()  # (B,7,64,64)
        flat = diff.flatten(2)                           # (B,7,4096)
        denom = flat.sum(dim=-1) + 1e-6
        cx = (flat @ self.motion_grid_x) / denom          # (B,7)
        cy = (flat @ self.motion_grid_y) / denom
        mass = flat.mean(dim=-1)
        log_mass = torch.log1p(mass * 100.0)
        dx = cx[:, 1:] - cx[:, :-1]                       # (B,6)
        dy = cy[:, 1:] - cy[:, :-1]
        speed = torch.sqrt(dx * dx + dy * dy + 1e-9)
        cur_x = cx[:, -1] + 0.5 * dx[:, -1]
        cur_y = cy[:, -1] + 0.5 * dy[:, -1]
        radius = torch.sqrt(cur_x * cur_x + cur_y * cur_y + 1e-9)
        vx = dx.mean(dim=1)
        vy = dy.mean(dim=1)
        vnorm = torch.sqrt(vx * vx + vy * vy + 1e-9)
        radial = (cur_x * vx + cur_y * vy) / (radius * vnorm + 1e-9)
        speed_mean = speed.mean(dim=1)
        speed_std = torch.sqrt(
            ((speed - speed_mean.unsqueeze(1)) ** 2).mean(dim=1) + 1e-9
        )
        speed_trend = speed[:, -1] - speed[:, 0]
        return torch.cat([
            cx, cy, log_mass, dx, dy, speed,
            cur_x.unsqueeze(1), cur_y.unsqueeze(1), radius.unsqueeze(1),
            radial.unsqueeze(1), speed_mean.unsqueeze(1),
            speed_std.unsqueeze(1), speed_trend.unsqueeze(1),
        ], dim=1)

    def _encode_both(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        history, dt_t, ui_t = self._check_inputs(history, dt, ui_state)
        b, t, _, _ = history.shape
        frames = history.reshape(b * t, 1, SEQ_SIZE, SEQ_SIZE)
        emb = self.frame_encoder(frames).view(b, t, self.frame_feat_dim)
        ctx = torch.cat([self.dt_encoder(dt_t), self.ui_encoder(ui_t)], dim=1)
        ctx_seq = ctx.unsqueeze(1).expand(b, t, self.context_dim)
        seq_out, _ = self.gru(torch.cat([emb, ctx_seq], dim=2))
        last = seq_out[:, -1]
        motion = self.motion_encoder(self._motion_features(history))
        z = self.fusion(torch.cat([last, ctx, motion], dim=1))
        return z, motion

    def encode(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._encode_both(history, dt=dt, ui_state=ui_state)[0]

    def forward(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z, motion = self._encode_both(history, dt=dt, ui_state=ui_state)
        out = self._event_outputs(z, time_context=motion)
        out["future_state"] = torch.sigmoid(self.state_head(z))
        return out


class VisualFeatureFIMPredictor(_FIMPredictorBase):
    """方案 A（对照）：Future State Head 直接预测 16×16 未来视觉特征。"""

    arch = ARCH_VISUAL

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.state_head = nn.Linear(self.fusion_dim, VISUAL_SIZE * VISUAL_SIZE)

    def forward(
        self,
        history: torch.Tensor,
        dt: torch.Tensor | None = None,
        ui_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.encode(history, dt=dt, ui_state=ui_state)
        out = self._event_outputs(z)
        out["future_state"] = torch.tanh(self.state_head(z)).view(
            -1, 1, VISUAL_SIZE, VISUAL_SIZE
        )
        return out


# 对外主入口使用选定的方案 B。
FIMPredictorV1 = StructuredFIMPredictor


def build_predictor(variant: str = "structured", **kwargs: Any) -> _FIMPredictorBase:
    key = variant.lower().strip()
    if key in ("motion", "structured_motion", "structured_gru_motion", ARCH_STRUCTURED_MOTION,
               "nano", "nano-58k"):
        return MotionStructuredFIMPredictor(**kwargs)
    if key in ("100k", "motion_100k", "motion-100k", "flash", "flash-100k"):
        cfg = dict(MOTION_CAPACITY_PRESETS["motion_100k"])
        cfg.update(kwargs)
        return MotionStructuredFIMPredictor(**cfg)
    if key in ("250k", "motion_250k", "motion-250k", "pro", "pro-250k"):
        cfg = dict(MOTION_CAPACITY_PRESETS["motion_250k"])
        cfg.update(kwargs)
        return MotionStructuredFIMPredictor(**cfg)
    if key in ("500k", "motion_500k", "motion-500k", "ultra", "ultra-500k"):
        cfg = dict(MOTION_CAPACITY_PRESETS["motion_500k"])
        cfg.update(kwargs)
        return MotionStructuredFIMPredictor(**cfg)
    if key in ("b", "structured", "structured_gru", ARCH_STRUCTURED):
        return StructuredFIMPredictor(**kwargs)
    if key in ("a", "visual", "visual_gru", ARCH_VISUAL):
        return VisualFeatureFIMPredictor(**kwargs)
    raise ValueError(f"unknown predictor variant: {variant!r}")


def _normalized_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    n = probs.shape[-1]
    entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
    return (entropy / float(torch.log(torch.tensor(float(n))))).clamp(0.0, 1.0)


def compute_uncertainty(
    change_logits: torch.Tensor,
    component_logits: torch.Tensor,
    intent_logits: torch.Tensor,
    time_mean: torch.Tensor,
    time_sigma: torch.Tensor,
    confidence_logit: torch.Tensor,
    *,
    threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> dict[str, torch.Tensor]:
    """从三个事件分布的归一化熵、置信度头和预测时间离散度计算不确定性。

    这是一个可解释的启发式分数（0=很确定，1=很不确定），不是经过校准的
    概率；阈值默认 0.55，需在阶段五验证集上检查 ECE/覆盖率后再调整。
    """
    event_entropy = (
        _normalized_entropy(change_logits)
        + _normalized_entropy(component_logits)
        + _normalized_entropy(intent_logits)
    ) / 3.0
    max_probs = (
        torch.softmax(change_logits, dim=-1).max(dim=-1).values
        + torch.softmax(component_logits, dim=-1).max(dim=-1).values
        + torch.softmax(intent_logits, dim=-1).max(dim=-1).values
    ) / 3.0
    confidence = (
        0.5 * torch.sigmoid(confidence_logit) + 0.5 * max_probs
    ).clamp(0.0, 1.0)
    time_uncertainty = (
        time_sigma / (time_mean.clamp_min(1e-3) + time_sigma + 1e-6)
    ).clamp(0.0, 1.0)
    score = (
        0.55 * event_entropy
        + 0.25 * (1.0 - confidence)
        + 0.20 * time_uncertainty
    ).clamp(0.0, 1.0)
    return {
        "event_entropy": event_entropy,
        "confidence": confidence,
        "uncertainty_score": score,
        "uncertainty_flag": score > float(threshold),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    path: str | Path,
    model: _FIMPredictorBase,
    meta: dict[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "meta": meta,
        "arch": model.arch,
        "model_config": {
            "ui_dim": model.ui_dim,
            "hidden": model.hidden,
            "context_dim": model.context_dim,
            "dropout": model.dropout_rate,
            "enc_channels": list(model.enc_channels),
            "fusion_dim": model.fusion_dim,
            **({"motion_dim": model.motion_dim} if isinstance(model, MotionStructuredFIMPredictor) else {}),
        },
        "classes": {
            "change_type": CHANGE_TYPES,
            "component": COMPONENTS,
            "intent": INTENTS,
        },
    }
    if isinstance(model, StructuredFIMPredictor):
        payload["state_feature_names"] = list(STATE_FEATURE_NAMES)
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[_FIMPredictorBase, dict[str, Any]]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    arch = ckpt.get("arch")
    if arch == ARCH_STRUCTURED_MOTION:
        model: _FIMPredictorBase = MotionStructuredFIMPredictor(**ckpt.get("model_config", {}))
    elif arch == ARCH_STRUCTURED:
        model = StructuredFIMPredictor(**ckpt.get("model_config", {}))
    elif arch == ARCH_VISUAL:
        model = VisualFeatureFIMPredictor(**ckpt.get("model_config", {}))
    else:
        raise ValueError(f"unknown arch in checkpoint: {arch!r}")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})


__all__ = [
    "ARCH_STRUCTURED", "ARCH_STRUCTURED_MOTION", "ARCH_VISUAL",
    "DEFAULT_UNCERTAINTY_THRESHOLD", "FIMPredictorV1",
    "MODEL_LINEUP", "MOTION_CAPACITY_PRESETS", "MOTION_FEATURE_DIM", "MotionStructuredFIMPredictor",
    "NUM_CHANGE", "NUM_COMPONENT", "NUM_INTENT",
    "PREFERRED_TIER", "PREFERRED_VARIANT",
    "SEQ_LEN", "SEQ_SIZE", "STATE_FEATURE_NAMES", "STRUCTURED_DIM",
    "StructuredFIMPredictor", "UI_DIM", "VISUAL_SIZE",
    "VisualFeatureFIMPredictor", "build_predictor", "compute_uncertainty",
    "count_parameters", "load_checkpoint", "save_checkpoint",
]