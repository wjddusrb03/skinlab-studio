"""Spatial loss-weighting masks used during training.

The Minecraft skin texture layout puts the entire head (front, back, top,
bottom, left, right) plus the hat second-layer in the top strip of the 64x64
texture (rows 0..16). When training at 512x512 with NEAREST upscale, this strip
maps to a 64x16 latent block (since the SD 1.5 VAE downsamples by 8x).

Weighting that block higher in the per-pixel MSE makes the model spend more
capacity on the face — addressing the observed weakness where eyes/mouth
detail is too coarse.
"""

from __future__ import annotations

import torch


def make_face_weight_mask(
    latent_h: int = 64,
    latent_w: int = 64,
    head_strip_h: int = 16,
    weight: float = 5.0,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Returns a (1, 1, latent_h, latent_w) tensor of weights for loss scaling.

    Region (rows 0..head_strip_h, all cols) gets `weight`; rest gets 1.0.
    """
    mask = torch.ones((1, 1, latent_h, latent_w), dtype=dtype)
    mask[:, :, :head_strip_h, :] = weight
    if device is not None:
        mask = mask.to(device)
    return mask
