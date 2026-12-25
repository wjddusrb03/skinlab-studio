"""An 8x8 conditional velocity field. One means an editable pixel."""

import math
import torch
from torch import nn


class FaceDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv2d(24, 64, 3, padding=1)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(8, 64),
                    nn.SiLU(),
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.GroupNorm(8, 64),
                    nn.SiLU(),
                    nn.Conv2d(64, 64, 3, padding=1),
                )
                for _ in range(4)
            ]
        )
        self.out = nn.Sequential(nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 3, 3, padding=1))
        y, x = torch.meshgrid(*[torch.linspace(-1, 1, 8)] * 2, indexing="ij")
        self.register_buffer("pos", torch.stack((y, x))[None], persistent=False)
        self.register_buffer(
            "freq", torch.tensor([1.0, 2.0, 4.0, 8.0])[None, :, None, None], persistent=False
        )

    def forward(self, noisy, known, mask, angle):
        visible = known * (1 - mask)
        f = torch.cat([noisy * mask, visible, mask], dim=1)
        t = angle * self.freq
        time = torch.cat([t.cos(), t.sin()], dim=1)
        x = torch.cat(
            [f, f.flip(-1), self.pos.expand(len(f), -1, -1, -1), time.expand(-1, -1, 8, 8)], dim=1
        )
        h = self.input(x.contiguous(memory_format=torch.channels_last))
        for layer in self.layers:
            h = h + layer(h)
        return self.out(h).float()


@torch.inference_mode()
def complete(net, base, mask, noise, steps=20):
    """Deterministic DDIM with fixed context. No target pixels enter the unknown region."""
    if steps < 1:
        raise ValueError("Expected at least one step")
    z = noise
    for i in range(steps, 0, -1):
        t = math.pi * 0.5 * i / steps
        u = math.pi * 0.5 * (i - 1) / steps
        v = net(z, base, mask, z.new_full((len(z), 1, 1, 1), t))
        clean = (math.cos(t) * z - math.sin(t) * v).clamp(-1, 1)
        eps = math.sin(t) * z + math.cos(t) * v
        z = math.cos(u) * clean + math.sin(u) * eps
    return torch.where(mask.bool(), z, base)
