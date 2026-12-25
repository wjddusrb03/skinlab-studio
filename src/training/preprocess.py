"""Preprocessing utilities for SD 1.5 LoRA training on Minecraft skins.

The SD VAE works on RGB only, so alpha is encoded via a chroma-key:
- transparent pixels become a sentinel color (default: pure magenta #FF00FF)
- after generation, pixels close to the sentinel are detected and set transparent

Skin textures are 64x64. We upscale to 512x512 with NEAREST so each skin pixel
becomes an 8x8 cell — this preserves hard edges that the model can learn.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.data.skin_format import SKIN_SIZE, ModelType, uv_masks

# Bright magenta — extremely uncommon in Minecraft skins (tested empirically).
CHROMA_KEY: tuple[int, int, int] = (255, 0, 255)
TRAIN_RESOLUTION = 512
TRAIN_SCALE = TRAIN_RESOLUTION // SKIN_SIZE  # 8


def chroma_key_encode(skin_rgba: Image.Image, threshold: int = 128) -> Image.Image:
    """Replace transparent pixels with the chroma-key color, return RGB image."""
    if skin_rgba.mode != "RGBA":
        skin_rgba = skin_rgba.convert("RGBA")
    arr = np.asarray(skin_rgba, dtype=np.uint8).copy()
    transparent = arr[..., 3] < threshold
    arr[transparent, 0] = CHROMA_KEY[0]
    arr[transparent, 1] = CHROMA_KEY[1]
    arr[transparent, 2] = CHROMA_KEY[2]
    return Image.fromarray(arr[..., :3], mode="RGB")


def chroma_key_decode(rgb: Image.Image, tolerance: int = 64) -> Image.Image:
    """Inverse: detect chroma-key pixels and set them transparent."""
    if rgb.mode != "RGB":
        rgb = rgb.convert("RGB")
    arr = np.asarray(rgb, dtype=np.int16)
    diff = np.abs(arr - np.array(CHROMA_KEY, dtype=np.int16)).sum(axis=-1)
    transparent_mask = diff < tolerance * 3
    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = arr.astype(np.uint8)
    rgba[..., 3] = np.where(transparent_mask, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def upscale_for_training(skin_rgba: Image.Image, resolution: int = TRAIN_RESOLUTION) -> Image.Image:
    """Chroma-key encode, then NEAREST upscale to training resolution. Returns RGB image."""
    if skin_rgba.size != (SKIN_SIZE, SKIN_SIZE):
        raise ValueError(f"expected {SKIN_SIZE}x{SKIN_SIZE} input, got {skin_rgba.size}")
    rgb = chroma_key_encode(skin_rgba)
    return rgb.resize((resolution, resolution), Image.NEAREST)


def downscale_from_inference(generated_rgb: Image.Image) -> Image.Image:
    """NEAREST downscale generated image to 64x64, then chroma-key decode to RGBA."""
    if generated_rgb.size != (TRAIN_RESOLUTION, TRAIN_RESOLUTION):
        # also allow other sizes — just downsample
        generated_rgb = generated_rgb.resize((SKIN_SIZE, SKIN_SIZE), Image.NEAREST)
    else:
        generated_rgb = generated_rgb.resize((SKIN_SIZE, SKIN_SIZE), Image.NEAREST)
    return chroma_key_decode(generated_rgb)


def apply_uv_mask(skin_rgba: Image.Image, model: ModelType = "classic") -> Image.Image:
    """Clear RGB and alpha outside the selected model's UV rectangles."""
    if skin_rgba.size != (64, 64):
        raise ValueError("Expected a 64x64 skin")
    arr = np.array(skin_rgba.convert("RGBA"))
    valid, _ = uv_masks(model)
    arr[~valid] = 0
    return Image.fromarray(arr)


TRIGGER_PROMPT = "mcskin_v1"


def format_caption(raw_caption: str, max_extra_chars: int = 180) -> str:
    """Add the LoRA trigger and truncate the descriptive part."""
    raw = (raw_caption or "").strip()
    if len(raw) > max_extra_chars:
        raw = raw[:max_extra_chars].rsplit(" ", 1)[0] + "..."
    if not raw:
        return TRIGGER_PROMPT
    return f"{TRIGGER_PROMPT}, {raw}"
