"""Validate raw skin files: format, completeness, quality filters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.data.skin_format import SKIN_SIZE, get_body_parts
from src.data.skin_io import InvalidSkinError, detect_model_type, load_skin


@dataclass
class ValidationResult:
    ok: bool
    reason: str = ""
    model_type: str = ""
    base_coverage: float = 0.0  # fraction of base-layer pixels that are opaque
    outer_coverage: float = 0.0  # fraction of outer-layer pixels that are opaque

    def __bool__(self) -> bool:
        return self.ok


def _coverage(arr: np.ndarray, parts_subset: dict, alpha_threshold: int = 16) -> float:
    """Mean opaque-pixel fraction across all face rectangles in parts_subset."""
    total_pixels = 0
    opaque = 0
    for cuboid in parts_subset.values():
        for x0, y0, x1, y1 in cuboid.faces().values():
            region = arr[y0:y1, x0:x1, 3]
            total_pixels += region.size
            opaque += int(np.sum(region > alpha_threshold))
    if total_pixels == 0:
        return 0.0
    return opaque / total_pixels


def validate_skin(path_or_image) -> ValidationResult:
    """Run validation pipeline on a skin file or already-loaded image.

    Filters:
    - must be a valid 64x64 (or auto-converted 64x32) skin
    - base layer must be at least 50% opaque (avoid mostly-empty skins)
    - model type must detect cleanly
    """
    try:
        if isinstance(path_or_image, Image.Image):
            img = path_or_image
            if img.size != (SKIN_SIZE, SKIN_SIZE):
                return ValidationResult(False, f"unexpected size {img.size}")
            if img.mode != "RGBA":
                img = img.convert("RGBA")
        else:
            img = load_skin(path_or_image)
    except InvalidSkinError as e:
        return ValidationResult(False, str(e))
    except Exception as e:
        return ValidationResult(False, f"load error: {type(e).__name__}: {e}")

    arr = np.asarray(img)

    parts = get_body_parts("classic")
    base_names = {"head", "body", "right_arm", "left_arm", "right_leg", "left_leg"}
    outer_names = {"hat", "jacket", "right_sleeve", "left_sleeve", "right_pants", "left_pants"}
    base_subset = {k: v for k, v in parts.items() if k in base_names}
    outer_subset = {k: v for k, v in parts.items() if k in outer_names}

    base_cov = _coverage(arr, base_subset)
    outer_cov = _coverage(arr, outer_subset)

    if base_cov < 0.5:
        return ValidationResult(
            False,
            f"base layer too sparse ({base_cov:.0%} opaque)",
            base_coverage=base_cov,
            outer_coverage=outer_cov,
        )

    model_type = detect_model_type(img)

    return ValidationResult(
        ok=True,
        model_type=model_type,
        base_coverage=base_cov,
        outer_coverage=outer_cov,
    )
