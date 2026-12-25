"""Minecraft skin texture UV layout (64x64 format, 1.8+).

A skin texture is a 64x64 RGBA image. Specific rectangles correspond to faces of
body-part cuboids. Each cuboid has 6 faces (top, bottom, right, front, left, back).
The outer layer (hat, jacket, sleeves, pants) is a slightly larger overlay.

Coordinates are (x_min, y_min, x_max, y_max) — PIL crop convention, y grows down.
"""

from dataclasses import dataclass
from typing import Literal
from functools import lru_cache

import numpy as np

SKIN_SIZE = 64

ModelType = Literal["classic", "slim"]
FaceName = Literal["top", "bottom", "right", "front", "left", "back"]


@dataclass(frozen=True)
class CuboidUV:
    """UV rectangles for the 6 faces of a body part cuboid."""

    top: tuple[int, int, int, int]
    bottom: tuple[int, int, int, int]
    right: tuple[int, int, int, int]
    front: tuple[int, int, int, int]
    left: tuple[int, int, int, int]
    back: tuple[int, int, int, int]

    def faces(self) -> dict[FaceName, tuple[int, int, int, int]]:
        return {
            "top": self.top,
            "bottom": self.bottom,
            "right": self.right,
            "front": self.front,
            "left": self.left,
            "back": self.back,
        }


# --- Base layer (Steve / classic 4px arms) ---

HEAD = CuboidUV(
    top=(8, 0, 16, 8),
    bottom=(16, 0, 24, 8),
    right=(0, 8, 8, 16),
    front=(8, 8, 16, 16),
    left=(16, 8, 24, 16),
    back=(24, 8, 32, 16),
)

BODY = CuboidUV(
    top=(20, 16, 28, 20),
    bottom=(28, 16, 36, 20),
    right=(16, 20, 20, 32),
    front=(20, 20, 28, 32),
    left=(28, 20, 32, 32),
    back=(32, 20, 40, 32),
)

RIGHT_ARM_CLASSIC = CuboidUV(
    top=(44, 16, 48, 20),
    bottom=(48, 16, 52, 20),
    right=(40, 20, 44, 32),
    front=(44, 20, 48, 32),
    left=(48, 20, 52, 32),
    back=(52, 20, 56, 32),
)

RIGHT_ARM_SLIM = CuboidUV(
    top=(44, 16, 47, 20),
    bottom=(47, 16, 50, 20),
    right=(40, 20, 44, 32),
    front=(44, 20, 47, 32),
    left=(47, 20, 51, 32),
    back=(51, 20, 54, 32),
)

LEFT_ARM_CLASSIC = CuboidUV(
    top=(36, 48, 40, 52),
    bottom=(40, 48, 44, 52),
    right=(32, 52, 36, 64),
    front=(36, 52, 40, 64),
    left=(40, 52, 44, 64),
    back=(44, 52, 48, 64),
)

LEFT_ARM_SLIM = CuboidUV(
    top=(36, 48, 39, 52),
    bottom=(39, 48, 42, 52),
    right=(32, 52, 36, 64),
    front=(36, 52, 39, 64),
    left=(39, 52, 43, 64),
    back=(43, 52, 46, 64),
)

RIGHT_LEG = CuboidUV(
    top=(4, 16, 8, 20),
    bottom=(8, 16, 12, 20),
    right=(0, 20, 4, 32),
    front=(4, 20, 8, 32),
    left=(8, 20, 12, 32),
    back=(12, 20, 16, 32),
)

LEFT_LEG = CuboidUV(
    top=(20, 48, 24, 52),
    bottom=(24, 48, 28, 52),
    right=(16, 52, 20, 64),
    front=(20, 52, 24, 64),
    left=(24, 52, 28, 64),
    back=(28, 52, 32, 64),
)

# --- Outer layer (hat / jacket / sleeves / pants) ---

HAT = CuboidUV(
    top=(40, 0, 48, 8),
    bottom=(48, 0, 56, 8),
    right=(32, 8, 40, 16),
    front=(40, 8, 48, 16),
    left=(48, 8, 56, 16),
    back=(56, 8, 64, 16),
)

JACKET = CuboidUV(
    top=(20, 32, 28, 36),
    bottom=(28, 32, 36, 36),
    right=(16, 36, 20, 48),
    front=(20, 36, 28, 48),
    left=(28, 36, 32, 48),
    back=(32, 36, 40, 48),
)

RIGHT_SLEEVE_CLASSIC = CuboidUV(
    top=(44, 32, 48, 36),
    bottom=(48, 32, 52, 36),
    right=(40, 36, 44, 48),
    front=(44, 36, 48, 48),
    left=(48, 36, 52, 48),
    back=(52, 36, 56, 48),
)

RIGHT_SLEEVE_SLIM = CuboidUV(
    top=(44, 32, 47, 36),
    bottom=(47, 32, 50, 36),
    right=(40, 36, 44, 48),
    front=(44, 36, 47, 48),
    left=(47, 36, 51, 48),
    back=(51, 36, 54, 48),
)

LEFT_SLEEVE_CLASSIC = CuboidUV(
    top=(52, 48, 56, 52),
    bottom=(56, 48, 60, 52),
    right=(48, 52, 52, 64),
    front=(52, 52, 56, 64),
    left=(56, 52, 60, 64),
    back=(60, 52, 64, 64),
)

LEFT_SLEEVE_SLIM = CuboidUV(
    top=(52, 48, 55, 52),
    bottom=(55, 48, 58, 52),
    right=(48, 52, 52, 64),
    front=(52, 52, 55, 64),
    left=(55, 52, 59, 64),
    back=(59, 52, 62, 64),
)

RIGHT_PANTS = CuboidUV(
    top=(4, 32, 8, 36),
    bottom=(8, 32, 12, 36),
    right=(0, 36, 4, 48),
    front=(4, 36, 8, 48),
    left=(8, 36, 12, 48),
    back=(12, 36, 16, 48),
)

LEFT_PANTS = CuboidUV(
    top=(4, 48, 8, 52),
    bottom=(8, 48, 12, 52),
    right=(0, 52, 4, 64),
    front=(4, 52, 8, 64),
    left=(8, 52, 12, 64),
    back=(12, 52, 16, 64),
)


def get_body_parts(model: ModelType = "classic") -> dict[str, CuboidUV]:
    """Return all body part UVs for the given model type."""
    arms_legs = {
        "right_arm": RIGHT_ARM_CLASSIC if model == "classic" else RIGHT_ARM_SLIM,
        "left_arm": LEFT_ARM_CLASSIC if model == "classic" else LEFT_ARM_SLIM,
        "right_sleeve": RIGHT_SLEEVE_CLASSIC if model == "classic" else RIGHT_SLEEVE_SLIM,
        "left_sleeve": LEFT_SLEEVE_CLASSIC if model == "classic" else LEFT_SLEEVE_SLIM,
    }
    return {
        "head": HEAD,
        "body": BODY,
        "right_leg": RIGHT_LEG,
        "left_leg": LEFT_LEG,
        "hat": HAT,
        "jacket": JACKET,
        "right_pants": RIGHT_PANTS,
        "left_pants": LEFT_PANTS,
        **arms_legs,
    }



BASE_PARTS = ("head", "body", "right_arm", "left_arm", "right_leg", "left_leg")


@lru_cache(maxsize=2)
def uv_masks(model: ModelType = "classic") -> tuple[np.ndarray, np.ndarray]:
    """Return read-only (valid, base) masks indexed by y, x."""
    if model not in ("classic", "slim"):
        raise ValueError("Expected classic or slim")
    valid = np.zeros((SKIN_SIZE, SKIN_SIZE), dtype=bool)
    base = np.zeros_like(valid)
    for name, part in get_body_parts(model).items():
        for x, y, u, v in part.faces().values():
            valid[y:v, x:u] = True
            if name in BASE_PARTS:
                base[y:v, x:u] = True
    valid.setflags(write=False)
    base.setflags(write=False)
    return valid, base


def _unused_regions():
    # Keep the old rectangular API for dataset filters and legacy metrics.
    valid, _ = uv_masks()
    for y, row in enumerate(valid):
        edges = np.flatnonzero(np.diff(np.r_[False, ~row, False]))
        for x, end in edges.reshape(-1, 2):
            yield (int(x), y, int(end), y + 1)


UNUSED_REGIONS = tuple(_unused_regions())
