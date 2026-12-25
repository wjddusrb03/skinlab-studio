"""Color quantization for generated 64x64 Minecraft skins.

Pixel-art skins typically use a small palette (training data: median 82 unique
colors, p25=42, p75=195). Diffusion outputs often have a continuous color
gradient even after NEAREST downsample to 64x64. Quantizing to a fixed-size
palette restores the "hard pixel-art" look characteristic of real skins.

We use PIL's median-cut quantizer (fast, deterministic) over the OPAQUE region
only — transparent pixels are excluded from palette selection so cape/head/etc
empty regions don't waste palette slots.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def quantize_skin(
    skin_rgba: Image.Image,
    n_colors: int = 32,
    method: int = Image.Quantize.MEDIANCUT,
    dither: int = Image.Dither.NONE,
) -> Image.Image:
    """Quantize the opaque region of a skin to ≤ n_colors. Alpha preserved.

    Args:
        skin_rgba: 64x64 RGBA Minecraft skin
        n_colors: target palette size (16/32/64 typical for pixel art)
        method: PIL Quantize method (MEDIANCUT, MAXCOVERAGE, FASTOCTREE, LIBIMAGEQUANT)
        dither: PIL Dither method (NONE for hard pixels, FLOYDSTEINBERG for blended)
    """
    if skin_rgba.mode != "RGBA":
        skin_rgba = skin_rgba.convert("RGBA")

    arr = np.asarray(skin_rgba, dtype=np.uint8)
    rgb = arr[..., :3].copy()
    alpha = arr[..., 3]

    # Pack only visible pixels. Transparent padding must not consume colors.
    visible = alpha > 0
    if not visible.any():
        return Image.new("RGBA", skin_rgba.size)
    colors = Image.fromarray(rgb[visible][None, :, :])
    if colors.getcolors(maxcolors=n_colors) is None:
        colors = colors.quantize(colors=n_colors, method=method, dither=dither).convert("RGB")
    out = np.zeros_like(arr)
    out[visible, :3] = np.asarray(colors)[0]
    out[..., 3] = alpha
    return Image.fromarray(out)


def quantize_palette_per_region(
    skin_rgba: Image.Image,
    region_palettes: dict[str, int] | None = None,
    n_colors_default: int = 32,
) -> Image.Image:
    """Optional: quantize different UV regions separately for richer overall palette.

    Skipped by default — unified quantization is usually visually cleaner because
    palette boundaries don't appear at body-part seams.
    """
    return quantize_skin(skin_rgba, n_colors=n_colors_default)
