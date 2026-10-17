"""Shared visual encoder for legacy and whole-sequence Model 2 checkpoints."""
import torch
from torch import nn


class FrameEncoder(nn.Module):
    """Small CNN: (B, C, H, W) -> (B, d_model). Game UI is simple; keep it light."""

    def __init__(self, in_ch: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), nn.ReLU(),   # H/2
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),      # H/4
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),     # H/8
            nn.Conv2d(128, d_model, 3, stride=2, padding=1), nn.ReLU(),  # H/16
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)
