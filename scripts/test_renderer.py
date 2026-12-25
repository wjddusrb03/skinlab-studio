"""Generate a colored test skin (each face distinct) and render preview montage.

If the renderer works, the montage will show:
- Head: red front, green back, blue right side, yellow left side
- Body: similar color scheme but darker
- Arms / legs: orange / cyan tones
- Outer layer: semi-transparent overlay
"""

from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_format import SKIN_SIZE, get_body_parts
from src.data.skin_render import render_montage, render_view


# (R, G, B) per face — alpha set to 255 for base, 180 for outer
FACE_COLORS_BASE: dict[str, tuple[int, int, int]] = {
    "front": (220, 60, 60),    # red
    "back": (60, 180, 60),     # green
    "right": (60, 100, 220),   # blue
    "left": (240, 220, 60),    # yellow
    "top": (180, 180, 180),    # gray
    "bottom": (90, 90, 90),    # dark gray
}


def hue_shift(rgb: tuple[int, int, int], shift: int) -> tuple[int, int, int]:
    return tuple(min(255, max(0, c + shift)) for c in rgb)  # type: ignore[return-value]


def build_test_skin() -> Image.Image:
    canvas = np.zeros((SKIN_SIZE, SKIN_SIZE, 4), dtype=np.uint8)
    parts = get_body_parts("classic")
    base_part_names = {"head", "body", "right_arm", "left_arm", "right_leg", "left_leg"}

    # Per-part hue shift to distinguish parts (kept small so face colors stay readable)
    part_shift = {
        "head": 0,
        "body": -30,
        "right_arm": -60,
        "left_arm": -60,
        "right_leg": -90,
        "left_leg": -90,
        "hat": 20,
        "jacket": 20,
        "right_sleeve": 20,
        "left_sleeve": 20,
        "right_pants": 20,
        "left_pants": 20,
    }

    for part_name, cuboid in parts.items():
        is_base = part_name in base_part_names
        alpha = 255 if is_base else 180
        for face_name, uv in cuboid.faces().items():
            x0, y0, x1, y1 = uv
            color = hue_shift(FACE_COLORS_BASE[face_name], part_shift.get(part_name, 0))
            canvas[y0:y1, x0:x1] = (*color, alpha)

    return Image.fromarray(canvas, mode="RGBA")


def main() -> None:
    skin = build_test_skin()
    test_skin_path = Path("data/processed/_test_colored.png")
    test_skin_path.parent.mkdir(parents=True, exist_ok=True)
    skin.save(test_skin_path)

    montage = render_montage(skin, model="classic", scale=8, with_outer=True)
    montage_path = Path("data/processed/_test_colored_montage.png")
    montage.save(montage_path)

    front_no_outer = render_view(skin, view="front", scale=8, with_outer=False)
    front_no_outer.save("data/processed/_test_colored_front_base_only.png")

    print(f"test skin: {test_skin_path}")
    print(f"montage (front/back/left/right): {montage_path}")
    print("front-only base layer saved for comparison.")


if __name__ == "__main__":
    main()
