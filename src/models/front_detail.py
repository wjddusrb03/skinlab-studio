"""Conditional generation on the composited 16 by 32 front of a Classic skin."""

import torch
from torch import nn
import torch.nn.functional as F


def coordinates():
    y, x = torch.meshgrid(torch.arange(32), torch.arange(16), indexing="ij")
    valid = ((x >= 4) & (x < 12)) | ((y >= 8) & (y < 20))
    return torch.stack(
        [valid, x / 7.5 - 1, y / 15.5 - 1, (x % 2) * 2 - 1, (y % 2) * 2 - 1, (y < 8), (y >= 20)]
    ).float()[None]


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(6, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(6, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class FrontDetail(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("coords", coordinates(), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(16, 48, 3, padding=1),
            *[Block(48) for _ in range(4)],
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 3, 3, padding=1),
        )

    @property
    def mask(self):
        return self.coords[:, :1]

    def forward(self, guide, current, t):
        coords = self.coords.expand(len(guide), -1, -1, -1)
        time = torch.cat([t, torch.sin(t * 3.141593), torch.cos(t * 3.141593)], 1).expand(
            -1, -1, 32, 16
        )
        inputs = torch.cat([guide, current, coords, time], 1)
        return self.net(inputs.contiguous(memory_format=torch.channels_last)).float() * self.mask


def coarsen(target):
    return F.interpolate(F.avg_pool2d(target, 2), scale_factor=2, mode="nearest")


def objective(model, target, method):
    guide = coarsen(target)
    t = torch.zeros_like(guide[:, :1, :1, :1])
    if method == "flow":
        t = torch.rand_like(t)
        source = (guide + 0.42 * torch.randn_like(guide)) * model.mask
    elif method == "regression":
        source = guide
    else:
        raise ValueError(method)
    delta = target - source
    pred = model(guide, source + t * delta, t)
    return (pred - delta).square().sum() / (model.mask.sum() * len(target) * 3)


@torch.inference_mode()
def generate(model, guide, method, seed=42, steps=14):
    t = torch.zeros_like(guide[:, :1, :1, :1])
    if method == "regression":
        return (guide + model(guide, guide, t)).clamp(-1, 1)
    if method != "flow" or not 1 <= steps <= 64:
        raise ValueError("Expected flow with 1 to 64 steps")
    rng = torch.Generator(device=guide.device).manual_seed(seed)
    noise = torch.randn(guide.shape, device=guide.device, generator=rng)
    x = (guide + 0.42 * noise) * model.mask
    for i in range(steps):
        x = x + model(guide, x, t + i / steps) / steps
    return x.clamp(-1, 1)
