"""FIM (Frame Intent Model): small multi-task CNN with 3 classification heads + confidence.

v2 (改造版) 相对 v1：
  * 帧编码器直接吃「当前帧 + 与最近历史帧的逐像素差分(运动)」共 6 通道 —— 显式运动线索，
    模型自己从 temporal 最后一帧算差分，对外 forward(frame, temporal, ax) 接口不变；
  * 时序编码器额外拼 1 通道「首尾帧差」共 9 通道；
  * 残差块 + Squeeze-Excitation 替换纯 Conv 堆叠，参数量约 60 万（仍远小于 5M 预算），
    TorchScript / ONNX 全静态可追踪（interpolate 用固定 scale_factor=2）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from synth import AX_DIM, CHANGE_TYPES, COMPONENTS, INTENTS

NUM_CHANGE = len(CHANGE_TYPES)
NUM_COMPONENT = len(COMPONENTS)
NUM_INTENT = len(INTENTS)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 分开 mean(3) / mean(2) 保证旧版 ONNX 导出器也识别
        w = x.mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)
        w = torch.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResBlock(nn.Module):
    """stride-2 残差块：Conv-BN-ReLU-Conv-BN-SE + 1x1 投影 shortcut。"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.skip(x)
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.se(self.bn2(self.conv2(h)))
        return F.relu(h + r, inplace=True)


class FIMModel(nn.Module):
    """Inputs:
      frame:    (B, 3, 128, 128) normalized RGB change crop
      temporal: (B, 8, 64, 64)   normalized grayscale previous frames
      ax:       (B, 48)          AX summary features

    Outputs dict:
      change_type (B,9), component (B,9), intent (B,8), confidence_logit (B,1)
    """

    def __init__(self, ax_dim: int = AX_DIM, dropout: float = 0.15):
        super().__init__()
        # 6 通道 = 当前帧(3) + 运动差分(3)：与 temporal 最后一帧（灰度，×2 上采样到 128）相减
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),          # 64
            ResBlock(32, 48, stride=2),                          # 32
            ResBlock(48, 72, stride=2),                          # 16
            ResBlock(72, 104, stride=2),                         # 8
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),                                        # 104*4 = 416
        )
        # 9 通道 = 8 帧历史 + 1 通道首尾差（时间趋势）
        self.temporal_encoder = nn.Sequential(
            nn.Conv2d(9, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(inplace=True),          # 32
            ResBlock(24, 40, stride=2),                          # 16
            ResBlock(40, 56, stride=2),                          # 8
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),                                        # 56*4 = 224
        )
        self.ax_encoder = nn.Sequential(
            nn.Linear(ax_dim, 96), nn.ReLU(inplace=True),
            nn.Linear(96, 96), nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Linear(416 + 224 + 96, 224),
            nn.LayerNorm(224),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(224, 192),
            nn.ReLU(inplace=True),
        )
        self.change_head = nn.Linear(192, NUM_CHANGE)
        self.component_head = nn.Linear(192, NUM_COMPONENT)
        self.intent_head = nn.Linear(192, NUM_INTENT)
        self.confidence_head = nn.Linear(192, 1)

    def forward(self, frame: torch.Tensor, temporal: torch.Tensor,
                ax: torch.Tensor) -> dict[str, torch.Tensor]:
        # 运动线索：最近历史帧（灰度 64x64）放大到 128x128 与当前帧相减
        prev = F.interpolate(temporal[:, -1:, :, :], scale_factor=2.0,
                             mode="bilinear", align_corners=False)
        motion = frame - prev.expand_as(frame)
        f = self.frame_encoder(torch.cat([frame, motion], dim=1))
        t_delta = temporal[:, -1:, :, :] - temporal[:, :1, :, :]
        t = self.temporal_encoder(torch.cat([temporal, t_delta], dim=1))
        a = self.ax_encoder(ax)
        z = self.fusion(torch.cat([f, t, a], dim=1))
        return {
            "change_type": self.change_head(z),
            "component": self.component_head(z),
            "intent": self.intent_head(z),
            "confidence_logit": self.confidence_head(z),
        }

    @torch.no_grad()
    def predict(self, frame: torch.Tensor, temporal: torch.Tensor,
                ax: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.forward(frame, temporal, ax)
        res: dict[str, torch.Tensor] = {}
        probs = {}
        for key in ("change_type", "component", "intent"):
            p = torch.softmax(out[key], dim=-1)
            probs[key] = p
            res[key] = p.argmax(dim=-1)
            res[f"{key}_probs"] = p
        res["confidence"] = torch.sigmoid(out["confidence_logit"]).squeeze(-1)
        # Blend head confidence with mean max-prob for a more stable score.
        mean_p = (probs["change_type"].max(-1).values
                  + probs["component"].max(-1).values
                  + probs["intent"].max(-1).values) / 3.0
        res["confidence"] = (0.5 * res["confidence"] + 0.5 * mean_p).clamp(0.0, 1.0)
        return res


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: FIMModel, meta: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "meta": meta,
        "classes": {
            "change_type": CHANGE_TYPES,
            "component": COMPONENTS,
            "intent": INTENTS,
        },
        "ax_dim": AX_DIM,
        "arch": "fim_v2_res_se_motion",
    }, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu"
                    ) -> tuple[FIMModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = FIMModel(ax_dim=ckpt.get("ax_dim", AX_DIM))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})


def select_device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if pref == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


if __name__ == "__main__":
    m = FIMModel()
    n = count_parameters(m)
    x = (torch.randn(2, 3, 128, 128), torch.randn(2, 8, 64, 64), torch.randn(2, AX_DIM))
    out = m(*x)
    print({k: tuple(v.shape) for k, v in out.items()}, "params:", n)
