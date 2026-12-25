"""Quality metrics for generated 64x64 Minecraft skins.

These are heuristic, automatic signals — not a substitute for human/VLM review.
Their job is to spot regressions cheaply between training runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from src.data.skin_format import SKIN_SIZE, UNUSED_REGIONS
from src.training.preprocess import CHROMA_KEY


@dataclass
class SkinMetrics:
    unique_colors: int            # opaque pixel color diversity
    opaque_ratio: float           # fraction of valid-UV pixels that are opaque
    edge_sharpness: float         # mean abs gradient over opaque region (0..255)
    chroma_residue: float         # fraction of opaque pixels still ~magenta (bad decode)
    invalid_uv_paint: float       # fraction of UNUSED_REGIONS pixels that are non-zero alpha
    color_quantization: float     # 0..1; 1 = many duplicate colors (good for pixel art)


def _unused_mask(size: int = SKIN_SIZE) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    for x0, y0, x1, y1 in UNUSED_REGIONS:
        mask[y0:y1, x0:x1] = True
    return mask


_UNUSED = _unused_mask()


def compute_metrics(skin_rgba: Image.Image) -> SkinMetrics:
    if skin_rgba.size != (SKIN_SIZE, SKIN_SIZE):
        skin_rgba = skin_rgba.resize((SKIN_SIZE, SKIN_SIZE), Image.NEAREST)
    if skin_rgba.mode != "RGBA":
        skin_rgba = skin_rgba.convert("RGBA")
    arr = np.asarray(skin_rgba, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.int16)
    alpha = arr[..., 3]

    valid_mask = ~_UNUSED
    opaque_mask = (alpha >= 128) & valid_mask
    n_valid = int(valid_mask.sum())
    n_opaque = int(opaque_mask.sum())

    if n_opaque == 0:
        return SkinMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    opaque_pixels = rgb[opaque_mask]
    unique_colors = len({tuple(p) for p in opaque_pixels.tolist()})

    chroma = np.array(CHROMA_KEY, dtype=np.int16)
    diff = np.abs(opaque_pixels - chroma).sum(axis=-1)
    chroma_residue = float((diff < 64 * 3).mean())

    pad_alpha = np.pad(alpha, 1, mode="edge")
    pad_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    dx = np.abs(pad_rgb[1:-1, 2:] - pad_rgb[1:-1, :-2]).sum(axis=-1) / 3
    dy = np.abs(pad_rgb[2:, 1:-1] - pad_rgb[:-2, 1:-1]).sum(axis=-1) / 3
    grad = (dx + dy) / 2
    edge_sharpness = float(grad[opaque_mask].mean())

    invalid_alpha = alpha[_UNUSED]
    invalid_uv_paint = float((invalid_alpha >= 128).mean()) if invalid_alpha.size else 0.0

    color_quantization = 1.0 - (unique_colors / max(n_opaque, 1))

    return SkinMetrics(
        unique_colors=unique_colors,
        opaque_ratio=n_opaque / max(n_valid, 1),
        edge_sharpness=edge_sharpness,
        chroma_residue=chroma_residue,
        invalid_uv_paint=invalid_uv_paint,
        color_quantization=color_quantization,
    )


def metrics_dict(skin_rgba: Image.Image) -> dict:
    return asdict(compute_metrics(skin_rgba))
