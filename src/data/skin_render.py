"""2D composite renderer for Minecraft skin previews.

Produces flat front / back / side views by extracting the relevant face rectangles
from the texture and arranging them in a T-pose. Useful for:
- Visual inspection of skins
- Feeding to vision-language models for auto-captioning
- Building montage thumbnails of training data

This is NOT a true 3D renderer — it's a flat composition. For a "Minecraft-like"
3D preview we'd render cubes with proper depth, but flat composition is enough
for both BLIP-2 captioning and human review at this stage.
"""

from __future__ import annotations

from typing import Literal

from PIL import Image

from src.data.skin_format import (
    CuboidUV,
    ModelType,
    get_body_parts,
)

ViewName = Literal["front", "back", "left", "right"]


def _crop_face(skin: Image.Image, uv: tuple[int, int, int, int]) -> Image.Image:
    return skin.crop(uv)


def _scale(img: Image.Image, factor: int) -> Image.Image:
    if factor == 1:
        return img
    w, h = img.size
    return img.resize((w * factor, h * factor), Image.NEAREST)


def _alpha_composite(base: Image.Image, overlay: Image.Image, pos: tuple[int, int]) -> None:
    """Composite overlay onto base in-place at pos."""
    region = base.crop((pos[0], pos[1], pos[0] + overlay.width, pos[1] + overlay.height))
    blended = Image.alpha_composite(region, overlay)
    base.paste(blended, pos)


def _arm_width(model: ModelType) -> int:
    return 4 if model == "classic" else 3


def render_view(
    skin: Image.Image,
    view: ViewName = "front",
    model: ModelType = "classic",
    scale: int = 4,
    with_outer: bool = True,
    bg: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """Render a single flat view of the skin in T-pose.

    Layout (viewer perspective; character's right is on viewer's left for front view).
    Canvas is 16 (or 14 for slim) wide x 32 tall in skin pixels, then scaled.
    """
    parts = get_body_parts(model)
    aw = _arm_width(model)
    canvas_w = aw * 2 + 8  # arm + body + arm
    canvas_h = 8 + 12 + 12  # head + (body=arm height) + legs

    canvas = Image.new("RGBA", (canvas_w, canvas_h), bg)

    head_x = (canvas_w - 8) // 2
    body_y = 8
    legs_y = body_y + 12
    body_x = aw  # body sits to the right of the right-arm column

    # Head, body, arms (mirrored for back view), legs — face name depends on view.
    face_for_view: dict[ViewName, str] = {
        "front": "front",
        "back": "back",
        "left": "left",
        "right": "right",
    }
    face = face_for_view[view]

    def part_face(name: str) -> Image.Image:
        cuboid: CuboidUV = parts[name]
        return _crop_face(skin, cuboid.faces()[face])  # type: ignore[index]

    if view in ("left", "right"):
        # In side projection the near arm covers the torso. A slim arm still
        # has depth 4, and its side face must not be clipped to width 3.
        near = view + "_"
        center = (canvas_w - 4) // 2
        for part, overlay, pos in (
            ("head", "hat", (head_x, 0)),
            (near + "arm", near + "sleeve", (center, body_y)),
            (near + "leg", near + "pants", (center, legs_y)),
        ):
            canvas.paste(part_face(part), pos)
            if with_outer:
                _alpha_composite(canvas, part_face(overlay), pos)
        return _scale(canvas, scale)

    # Head
    head_img = part_face("head")
    canvas.paste(head_img, (head_x, 0))

    # Body
    body_img = part_face("body")
    canvas.paste(body_img, (body_x, body_y))

    # Arms — for front view, character's right arm is on viewer's left.
    # For back view, that flips. We draw "viewer-left arm" and "viewer-right arm".
    if view == "front":
        viewer_left_arm = part_face("right_arm")
        viewer_right_arm = part_face("left_arm")
    else:
        viewer_left_arm = part_face("left_arm")
        viewer_right_arm = part_face("right_arm")

    canvas.paste(viewer_left_arm, (0, body_y))
    canvas.paste(viewer_right_arm, (body_x + 8, body_y))

    # Legs — same flip rule as arms.
    if view == "front":
        viewer_left_leg = part_face("right_leg")
        viewer_right_leg = part_face("left_leg")
    else:
        viewer_left_leg = part_face("left_leg")
        viewer_right_leg = part_face("right_leg")

    legs_x = (canvas_w - 8) // 2
    canvas.paste(viewer_left_leg, (legs_x, legs_y))
    canvas.paste(viewer_right_leg, (legs_x + 4, legs_y))

    if with_outer:
        # Outer layers (alpha composite over base).
        outer_pairs = {
            "hat": ("head", (head_x, 0)),
            "jacket": ("body", (body_x, body_y)),
        }
        for outer_name, (_base_name, pos) in outer_pairs.items():
            cuboid = parts[outer_name]
            overlay = _crop_face(skin, cuboid.faces()[face])  # type: ignore[index]
            _alpha_composite(canvas, overlay, pos)

        # Outer arms / legs respect the viewer-left/right flip.
        if view == "front":
            l_sleeve = parts["right_sleeve"]
            r_sleeve = parts["left_sleeve"]
            l_pants = parts["right_pants"]
            r_pants = parts["left_pants"]
        else:
            l_sleeve = parts["left_sleeve"]
            r_sleeve = parts["right_sleeve"]
            l_pants = parts["left_pants"]
            r_pants = parts["right_pants"]

        if l_sleeve is not None:
            _alpha_composite(canvas, _crop_face(skin, l_sleeve.faces()[face]), (0, body_y))  # type: ignore[index]
        if r_sleeve is not None:
            _alpha_composite(canvas, _crop_face(skin, r_sleeve.faces()[face]), (body_x + 8, body_y))  # type: ignore[index]
        if l_pants is not None:
            _alpha_composite(canvas, _crop_face(skin, l_pants.faces()[face]), (legs_x, legs_y))  # type: ignore[index]
        if r_pants is not None:
            _alpha_composite(canvas, _crop_face(skin, r_pants.faces()[face]), (legs_x + 4, legs_y))  # type: ignore[index]

    return _scale(canvas, scale)


def render_montage(
    skin: Image.Image,
    model: ModelType = "classic",
    scale: int = 4,
    with_outer: bool = True,
    gap: int = 2,
    bg: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """Render front + back + left + right side-by-side."""
    views: list[ViewName] = ["front", "back", "left", "right"]
    rendered = [render_view(skin, v, model, scale, with_outer, bg) for v in views]
    h = max(img.height for img in rendered)
    w = sum(img.width for img in rendered) + gap * (len(rendered) - 1)
    out = Image.new("RGBA", (w, h), bg)
    x = 0
    for img in rendered:
        out.paste(img, (x, h - img.height))
        x += img.width + gap
    return out
