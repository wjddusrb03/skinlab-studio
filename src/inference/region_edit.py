"""Apply an agent's declarative edits within user-approved UV parts only."""

import re

import numpy as np
from PIL import Image

from src.data.skin_format import BASE_PARTS, get_body_parts, uv_masks


def apply_edits(
    image: Image.Image, commands: list[dict], allowed: list[str], model: str = "classic"
) -> Image.Image:
    """Use face-local coordinates. Refuse the whole batch on any invalid operation."""
    if image.size != (64, 64):
        raise ValueError("Expected a 64x64 skin")
    if not isinstance(commands, list) or not 1 <= len(commands) <= 4096:
        raise ValueError("Expected a list of 1–4096 edits")
    uv_masks(model)
    parts = get_body_parts(model)
    arr = np.array(image.convert("RGBA"))
    for op in commands:
        if not isinstance(op, dict) or set(op) - {"part", "face", "box", "color"}:
            raise ValueError("Expected part, face, box and color")
        part, face = op.get("part"), op.get("face")
        if part not in allowed or part not in parts:
            raise ValueError(f"Locked or unknown part: {part}")
        faces = parts[part].faces()
        if not isinstance(face, str) or face not in faces:
            raise ValueError(f"Unknown face: {face}")
        x, y, u, v = faces[face]
        box = op.get("box")
        if not isinstance(box, list) or len(box) != 4 or not all(type(i) is int for i in box):
            raise ValueError("box must be [left, top, right, bottom] with integer coordinates")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= u - x and 0 <= y0 < y1 <= v - y):
            raise ValueError(f"Edit exceeds {part}.{face} ({u - x}×{v - y})")
        color = op.get("color")
        if not isinstance(color, str) or not re.fullmatch(
            r"#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?", color
        ):
            raise ValueError("Color must be #RRGGBB or #RRGGBBAA")
        rgba = bytes.fromhex(color[1:] + ("ff" if len(color) == 7 else ""))
        if part in BASE_PARTS and rgba[3] != 255:
            raise ValueError("Base pixels must be opaque")
        arr[y + y0 : y + y1, x + x0 : x + x1] = tuple(rgba)
    return Image.fromarray(arr)
