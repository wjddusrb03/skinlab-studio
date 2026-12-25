"""Predict four 8x8 views from a composited, opaque 8x8 front texture."""

import torch
from torch import nn

VIEWS = ("left", "back", "right", "top")


def constant_hair(front):
    # Mean colour across the upper two rows, copied onto every hidden face.
    return front[:, :, :2, :].mean((2, 3), keepdim=True)


class HeadViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_features = nn.Sequential(
            nn.Flatten(), nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 4 * 8 * 8)
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1), nn.SiLU()
        )
        self.block = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1), nn.SiLU()
        )
        self.out = nn.Conv2d(48, len(VIEWS) * 3, 1)
        y, x = torch.meshgrid(torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 8), indexing="ij")
        self.register_buffer("pos", torch.stack((y, x))[None], persistent=False)

    def forward(self, front):
        base = constant_hair(front)
        code = self.global_features(front).view(-1, 4, 8, 8)
        xx = torch.cat((front, front - base, code, self.pos.expand(len(front), -1, -1, -1)), dim=1)
        h = self.encoder(xx.contiguous(memory_format=torch.channels_last))
        pred = self.out(h + self.block(h)).float().reshape(-1, len(VIEWS), 3, 8, 8)
        return pred + base[:, None]
