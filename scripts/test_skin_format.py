"""Smoke test: build a synthetic skin from skin_format regions, then re-load it."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_format import SKIN_SIZE, get_body_parts
from src.data.skin_io import detect_model_type, has_outer_layer, load_skin, save_skin


def build_synthetic_classic_skin() -> Image.Image:
    """Fill every defined region with a distinct color — no transparent gaps in body parts."""
    canvas = np.zeros((SKIN_SIZE, SKIN_SIZE, 4), dtype=np.uint8)
    # Skin tone for base layer
    base_color = np.array([222, 184, 135, 255], dtype=np.uint8)
    # Cyan-ish for outer layer (so we can verify has_outer_layer detects it)
    outer_color = np.array([100, 200, 200, 200], dtype=np.uint8)
    parts = get_body_parts("classic")
    base_part_names = {"head", "body", "right_arm", "left_arm", "right_leg", "left_leg"}
    for name, cuboid in parts.items():
        color = base_color if name in base_part_names else outer_color
        for face_uv in cuboid.faces().values():
            x0, y0, x1, y1 = face_uv
            canvas[y0:y1, x0:x1] = color
    return Image.fromarray(canvas, mode="RGBA")


def main() -> None:
    out = Path("data/processed/_smoketest_classic.png")
    skin = build_synthetic_classic_skin()
    save_skin(skin, out)
    print(f"wrote {out}")

    # Round-trip
    loaded = load_skin(out)
    assert loaded.size == (SKIN_SIZE, SKIN_SIZE), f"unexpected size {loaded.size}"

    model = detect_model_type(loaded)
    print(f"detected model: {model}")
    assert model == "classic", f"expected classic, got {model}"

    outer = has_outer_layer(loaded)
    print("outer layers detected:", outer)
    expected_outer = {"hat", "jacket", "right_sleeve", "left_sleeve", "right_pants", "left_pants"}
    missing = expected_outer - {k for k, v in outer.items() if v}
    assert not missing, f"outer layers not detected: {missing}"

    print("OK - skin_format/skin_io round trip passed")


if __name__ == "__main__":
    main()
