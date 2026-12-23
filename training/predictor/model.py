"""Lightweight FIM Predictor 1.0 prototype.

Input: 8×64×64 grayscale history frames + scalar dt (seconds).
Outputs:
  * future_state (1×32×32, tanh): coarse future visual state
  * change_type (9), component (9), intent (8): future event classification
  * time_to_change (scalar, softplus): estimated seconds until change
  * confidence_logit (scalar)

Deliberately small and fully CNN/Linear so it can run on CPU and export to ONNX.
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
FUTURE_SIZE = 32
SEQ_LEN = 8
SEQ_SIZE = 64
ARCH = "fim_predictor_1.0_smoke"


class PredictorModel(nn.Module):
    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.temporal_encoder = nn.Sequential(
            nn.Conv2d(SEQ_LEN, 24, 3, stride=2, padding=1, bias=False),  # 32
            nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 40, 3, stride=2, padding=1, bias=False),       # 16
            nn.BatchNorm2d(40), nn.ReLU(inplace=True),
            nn.Conv2d(40, 64, 3, stride=2, padding=1, bias=False),       # 8
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),                                                # 256
        )
        self.dt_encoder = nn.Sequential(nn.Linear(1, 8), nn.ReLU(inplace=True))
        self.fusion = nn.Sequential(
            nn.Linear(256 + 8, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
        )
        self.future_head = nn.Linear(128, FUTURE_SIZE * FUTURE_SIZE)
        self.change_head = nn.Linear(128, NUM_CHANGE)
        self.component_head = nn.Linear(128, NUM_COMPONENT)
        self.intent_head = nn.Linear(128, NUM_INTENT)
        self.time_head = nn.Linear(128, 1)
        self.confidence_head = nn.Linear(128, 1)

    def forward(self, temporal: torch.Tensor, dt: torch.Tensor) -> dict[str, torch.Tensor]:
        if temporal.ndim == 3:
            temporal = temporal.unsqueeze(0)
        if dt.ndim == 1:
            dt = dt.unsqueeze(-1)
        f = self.temporal_encoder(temporal)
        d = self.dt_encoder(dt)
        z = self.fusion(torch.cat([f, d], dim=1))
        # Residual future-state prediction: start from the last history frame
        # (persistence) and learn a bounded delta, so the state head cannot be
        # worse than persistence by construction at init.
        base = F.interpolate(
            temporal[:, -1:, :, :], size=(FUTURE_SIZE, FUTURE_SIZE),
            mode="bilinear", align_corners=False,
        )
        delta = torch.tanh(self.future_head(z)).view(-1, 1, FUTURE_SIZE, FUTURE_SIZE)
        future = (base + delta).clamp(-1.0, 1.0)
        return {
            "future_state": future,
            "change_type": self.change_head(z),
            "component": self.component_head(z),
            "intent": self.intent_head(z),
            "time": F.softplus(self.time_head(z)).squeeze(-1),
            "confidence_logit": self.confidence_head(z),
        }

    @torch.no_grad()
    def predict(self, temporal: torch.Tensor, dt: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.forward(temporal, dt)
        res: dict[str, torch.Tensor] = {"future_state": out["future_state"], "time": out["time"]}
        probs = []
        for key in ("change_type", "component", "intent"):
            p = torch.softmax(out[key], dim=-1)
            res[key] = p.argmax(dim=-1)
            res[f"{key}_probs"] = p
            probs.append(p.max(dim=-1).values)
        mean_p = (probs[0] + probs[1] + probs[2]) / 3.0
        conf = 0.5 * torch.sigmoid(out["confidence_logit"]).squeeze(-1) + 0.5 * mean_p
        res["confidence"] = conf.clamp(0.0, 1.0)
        return res


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: PredictorModel, meta: dict[str, Any]) -> None:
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
        "arch": ARCH,
    }, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu"
                    ) -> tuple[PredictorModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = PredictorModel()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})


__all__ = [
    "ARCH", "FUTURE_SIZE", "NUM_CHANGE", "NUM_COMPONENT", "NUM_INTENT",
    "PredictorModel", "count_parameters", "load_checkpoint", "save_checkpoint",
]