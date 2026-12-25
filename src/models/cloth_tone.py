"""Learn one luminance residual for clothing while keeping each pixel's chroma."""

import torch
from torch import nn
import torch.nn.functional as F

from src.models.front_detail import coordinates, Block


class ClothTone(nn.Module):
    def __init__(self):
        super().__init__()
        coords = coordinates()
        self.register_buffer("coords", coords, persistent=False)
        mask = coords[:, :1].clone()
        mask[:, :, :8] = 0
        mask[:, :, 29:] = 0
        mask[:, :, 18:20, :4] = 0
        mask[:, :, 18:20, 12:] = 0
        self.register_buffer("mask", mask, persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(10, 24, 3, padding=1),
            Block(24),
            Block(24),
            Block(24),
            nn.GroupNorm(6, 24),
            nn.SiLU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )

    def forward(self, guide):
        x = torch.cat([guide, self.coords.expand(len(guide), -1, -1, -1)], 1)
        return (
            self.net(x.contiguous(memory_format=torch.channels_last)).float().tanh()
            * (24 / 127.5)
            * self.mask
        )


def flatten_tones(x, mask, strength):
    # Suppress small value steps within each 4x4 block, retaining hue and sharp edges.
    lum = x.mean(1, keepdim=True)
    mean = F.interpolate(F.avg_pool2d(lum, 4), scale_factor=4, mode="nearest")
    delta = lum - mean
    detail = delta * torch.exp(-((delta / 0.39) ** 2))
    return (x - strength * mask * detail).clamp(-1, 1)
