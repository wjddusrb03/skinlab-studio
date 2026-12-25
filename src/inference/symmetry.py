"""Symmetry enforcement post-processing for Minecraft skins.

Most Minecraft characters have symmetric faces, bodies, and limbs. Diffusion
output is often slightly off-symmetric, hurting the iconic blocky look. This
post-processor mirrors selected UV regions to enforce left-right symmetry.

Two operations:
1. Within-face symmetry: mirror the left half of a single face onto its right
   (e.g. HEAD.front becomes left-right symmetric).
2. Cross-part symmetry: mirror RIGHT_ARM faces onto LEFT_ARM (and vice versa
   for the side faces, which swap on mirror).

`strength` blends the symmetric version with the original (0.0 = no change,
1.0 = matching colors where both sides are visible). Alpha is unchanged.

Usage:
  from src.inference.symmetry import enforce_symmetry
  skin = enforce_symmetry(skin, strength=0.7)
"""
from __future__ import annotations

from PIL import Image
import numpy as np

from src.data.skin_format import (
    BODY, HAT, HEAD, JACKET,
    LEFT_ARM_CLASSIC, LEFT_ARM_SLIM, LEFT_LEG,
    LEFT_SLEEVE_CLASSIC, LEFT_SLEEVE_SLIM,
    RIGHT_ARM_CLASSIC, RIGHT_ARM_SLIM, RIGHT_LEG,
    RIGHT_SLEEVE_CLASSIC, RIGHT_SLEEVE_SLIM,
)


def _blend_visible(original: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Only blend two visible colors. Never invent or erase overlay pixels."""
    both = (original[..., 3] > 0) & (other[..., 3] > 0)
    result = original.copy()
    result[both, :3] = (original[both, :3] + other[both, :3]) * 0.5
    return result


def _within_face(arr: np.ndarray, region: tuple[int, int, int, int],
                 strength: float) -> None:
    """In-place: average a face region with its horizontal mirror."""
    x0, y0, x1, y1 = region
    if x1 <= x0 or y1 <= y0 or strength <= 0.0:
        return
    crop = arr[y0:y1, x0:x1].astype(np.float32)
    mirrored = crop[:, ::-1, :]
    sym = _blend_visible(crop, mirrored)
    out = crop * (1.0 - strength) + sym * strength
    arr[y0:y1, x0:x1] = np.rint(out).astype(np.uint8)


def _cross_pair(arr: np.ndarray,
                region_a: tuple[int, int, int, int],
                region_b: tuple[int, int, int, int],
                strength: float) -> None:
    """In-place: blend region_b with the horizontally mirrored region_a (and vice versa).

    With strength=1.0 both regions become each other's mirror.
    """
    x0a, y0a, x1a, y1a = region_a
    x0b, y0b, x1b, y1b = region_b
    if strength <= 0.0:
        return
    crop_a = arr[y0a:y1a, x0a:x1a].astype(np.float32)
    crop_b = arr[y0b:y1b, x0b:x1b].astype(np.float32)
    if crop_a.shape != crop_b.shape:
        return
    mirror_a = crop_a[:, ::-1, :]
    mirror_b = crop_b[:, ::-1, :]
    sym_b = _blend_visible(crop_b, mirror_a)
    sym_a = _blend_visible(crop_a, mirror_b)
    out_a = crop_a * (1.0 - strength) + sym_a * strength
    out_b = crop_b * (1.0 - strength) + sym_b * strength
    arr[y0a:y1a, x0a:x1a] = np.rint(out_a).astype(np.uint8)
    arr[y0b:y1b, x0b:x1b] = np.rint(out_b).astype(np.uint8)


# Default symmetry profile — tested for natural results without robotic feel.
DEFAULT_PARTS: tuple[str, ...] = (
    "head_front",   # face — most important
    "head_back",
    "head_top",
    "hat_front",
    "hat_back",
    "hat_top",
    "body_front",   # torso clothing
    "body_back",
    "jacket_front",
    "jacket_back",
    "arms",         # right_arm <-> left_arm
    "legs",         # right_leg <-> left_leg
    "sleeves",      # outer arm layer
)

ALL_PARTS = DEFAULT_PARTS + ("body_top",)


def enforce_symmetry(
    skin: Image.Image,
    *,
    strength: float = 0.7,
    parts: tuple[str, ...] | list[str] | None = None,
    model_type: str = "classic",
) -> Image.Image:
    """Apply selectable symmetry post-processing to a 64x64 RGBA skin.

    Args:
        skin: input PIL image (will be converted to RGBA).
        strength: blend factor, 0.0 (no change) .. 1.0 (perfect symmetry). 0.7 default.
        parts: which regions to symmetrize. None = DEFAULT_PARTS.
            Within-face: head_front, head_back, head_top, hat_front, hat_back,
                         hat_top, body_front, body_back, body_top, jacket_front,
                         jacket_back
            Cross-part:  arms, sleeves, legs
        model_type: "classic" (4px arms) or "slim" (3px arms).
    """
    if not 0 <= strength <= 1:
        raise ValueError("Symmetry strength must be in [0,1]")
    if parts is None:
        parts = DEFAULT_PARTS
    parts_set = set(parts)

    arr = np.asarray(skin.convert("RGBA")).copy()

    # Within-face symmetry table
    within_targets = {
        "head_front":   HEAD.front,
        "head_back":    HEAD.back,
        "head_top":     HEAD.top,
        "hat_front":    HAT.front,
        "hat_back":     HAT.back,
        "hat_top":      HAT.top,
        "body_front":   BODY.front,
        "body_back":    BODY.back,
        "body_top":     BODY.top,
        "jacket_front": JACKET.front,
        "jacket_back":  JACKET.back,
    }
    for name, region in within_targets.items():
        if name in parts_set:
            _within_face(arr, region, strength)

    # Cross-part symmetry (arms, legs)
    if "arms" in parts_set:
        ra = RIGHT_ARM_SLIM if model_type == "slim" else RIGHT_ARM_CLASSIC
        la = LEFT_ARM_SLIM if model_type == "slim" else LEFT_ARM_CLASSIC
        _cross_pair(arr, ra.front, la.front, strength)
        _cross_pair(arr, ra.back, la.back, strength)
        _cross_pair(arr, ra.top, la.top, strength)
        _cross_pair(arr, ra.bottom, la.bottom, strength)
        # On mirroring, the right and left side faces swap
        _cross_pair(arr, ra.left, la.right, strength)
        _cross_pair(arr, ra.right, la.left, strength)

    if "sleeves" in parts_set:
        rs = RIGHT_SLEEVE_SLIM if model_type == "slim" else RIGHT_SLEEVE_CLASSIC
        ls = LEFT_SLEEVE_SLIM if model_type == "slim" else LEFT_SLEEVE_CLASSIC
        _cross_pair(arr, rs.front, ls.front, strength)
        _cross_pair(arr, rs.back, ls.back, strength)
        _cross_pair(arr, rs.top, ls.top, strength)
        _cross_pair(arr, rs.bottom, ls.bottom, strength)
        _cross_pair(arr, rs.left, ls.right, strength)
        _cross_pair(arr, rs.right, ls.left, strength)

    if "legs" in parts_set:
        _cross_pair(arr, RIGHT_LEG.front, LEFT_LEG.front, strength)
        _cross_pair(arr, RIGHT_LEG.back, LEFT_LEG.back, strength)
        _cross_pair(arr, RIGHT_LEG.top, LEFT_LEG.top, strength)
        _cross_pair(arr, RIGHT_LEG.bottom, LEFT_LEG.bottom, strength)
        _cross_pair(arr, RIGHT_LEG.left, LEFT_LEG.right, strength)
        _cross_pair(arr, RIGHT_LEG.right, LEFT_LEG.left, strength)

    return Image.fromarray(arr, "RGBA")
