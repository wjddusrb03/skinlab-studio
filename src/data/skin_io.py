"""Load, save, and validate Minecraft skin PNG files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_format import SKIN_SIZE, ModelType, get_body_parts


class InvalidSkinError(ValueError):
    """Raised when a file is not a valid 64x64 Minecraft skin."""


def load_skin(path: str | Path) -> Image.Image:
    """Load a skin file and return as 64x64 RGBA PIL Image.

    Auto-converts the legacy 64x32 format by stretching to 64x64 (top half preserved,
    bottom half left transparent). Raises InvalidSkinError for unsupported sizes.
    """
    path = Path(path)
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    if (w, h) == (SKIN_SIZE, SKIN_SIZE):
        return img
    if (w, h) == (64, 32):
        canvas = Image.new("RGBA", (SKIN_SIZE, SKIN_SIZE), (0, 0, 0, 0))
        canvas.paste(img, (0, 0))
        return canvas
    raise InvalidSkinError(f"unsupported skin size {w}x{h} (expected 64x64 or 64x32): {path}")


def save_skin(img: Image.Image, path: str | Path) -> None:
    """Save a 64x64 RGBA image as PNG."""
    path = Path(path)
    if img.size != (SKIN_SIZE, SKIN_SIZE):
        raise InvalidSkinError(f"skin must be {SKIN_SIZE}x{SKIN_SIZE}, got {img.size}")
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)


def detect_model_type(img: Image.Image) -> ModelType:
    """Slim arms leave the outside two columns of the classic back faces blank."""
    if img.size != (SKIN_SIZE, SKIN_SIZE):
        raise InvalidSkinError(f"need 64x64 skin, got {img.size}")
    alpha = np.asarray(img.convert("RGBA"))[..., 3]
    classic_only = np.stack([alpha[20:32, 54:56], alpha[52:64, 46:48]])
    return "classic" if (classic_only > 16).mean() >= 0.5 else "slim"


def has_outer_layer(img: Image.Image, alpha_threshold: int = 16) -> dict[str, bool]:
    """Check which outer-layer parts (hat, jacket, sleeves, pants) have visible pixels."""
    if img.size != (SKIN_SIZE, SKIN_SIZE):
        raise InvalidSkinError(f"need 64x64 skin, got {img.size}")
    arr = np.asarray(img)
    parts = get_body_parts("classic")
    outer = ["hat", "jacket", "right_sleeve", "left_sleeve", "right_pants", "left_pants"]
    result: dict[str, bool] = {}
    for name in outer:
        cuboid = parts[name]
        for face_uv in cuboid.faces().values():
            x0, y0, x1, y1 = face_uv
            region = arr[y0:y1, x0:x1, 3]
            if np.any(region > alpha_threshold):
                result[name] = True
                break
        else:
            result[name] = False
    return result
