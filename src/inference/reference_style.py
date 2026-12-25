"""Optional pixel-art candidates from visible colours and garment descriptions."""

import re

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.details import block, face_pixels, rgb, shade
from src.inference.reference import visible
from src.inference.accessories import on_head, on_coat, skirt, HAT, SKIRT
from src.inference.retouch import region_mask, validate_skin

IRISES = {
    "brown": "#914F22",
    "amber": "#BB7315",
    "blue": "#2A68B7",
    "green": "#287A54",
    "purple": "#6939A0",
    "red": "#AB3140",
    "pink": "#C44E87",
    "gray": "#626B78",
    "gold": "#B07510",
    "black": "#332B30",
    "teal": "#177779",
}


def paint(target, key, side, color, levels):
    tile = block(target, get_body_parts(), key, side)
    y, x = np.indices(tile.shape[:2])
    brightness = np.asarray(levels(y, x))
    tile[:, :, :3] = np.clip(np.rint(brightness[..., None] * color), 0, 255).astype(np.uint8)
    tile[:, :, 3] = 255
    return tile


def hair_style(a, colors, info):
    parts = get_body_parts()
    hair = colors["hair"]
    eyes = next((rgb(v) for k, v in IRISES.items() if k in info["eyes"].lower()), rgb("#393443"))
    style = "fringe" if re.search("bangs|fringe", info["hair"], re.I) else "parted"
    face_pixels(a, parts, style, colors["face"], eyes, hair)
    for side in ("left", "right", "back", "top", "bottom"):

        def strands(y, x):
            return (
                0.83
                + 0.16 * (y < 3)
                + 0.13 * ((x + 2 * y) % 7 == 1)
                - 0.1 * ((x * 3 + y) % 6 == 0)
                + 0.11 * (y == 2)
            )

        tile = paint(a, "head", side, hair, strands)
        layer = block(a, parts, "hat", side)
        if side == "bottom":
            tile[1:6, 2:6, :3] = shade(colors["face"], 0.72)
        else:
            y, x = np.indices((8, 8))
            raised = (y < 2) | ((x % 3 == 0) & (y < 6)) | ((y == 6) & (x % 2 == 0))
            if side == "top":
                raised[:] = True
            layer[raised] = tile[raised]


def outerwear(a, colors, info):
    parts = get_body_parts()
    primary = colors["top"]
    details = (info["top"] + " " + info["accessory"]).lower()
    opening = bool(re.search("jacket|coat|cardigan|blazer|zip", details)) and visible(info["inner"])
    for side in parts["body"].faces():
        body = paint(
            a,
            "body",
            side,
            primary,
            lambda y, x: (
                0.96
                + 0.12 * (y < 3)
                - 0.14 * ((x == 0) | (x == 7))
                - 0.09 * (y > 7)
                + 0.07 * ((x + y) % 5 == 0)
            ),
        )
        layer = block(a, parts, "jacket", side)
        if side in ("top", "bottom"):
            continue
        body[10:, :, :3] = shade(primary, 0.62)
        layer[10] = body[10]
        if side == "front":
            if opening:
                body[:, 2:6, :3] = colors["inner"]
                body[8:11, 2:6, :3] = shade(colors["inner"], 0.9)
                for x in (1, 6):
                    layer[1:10, x, :3] = shade(primary, 0.70)
                    layer[1:10, x, 3] = 255
                for x in (2, 5):
                    layer[1:3, x, :3] = shade(primary, 0.65)
                    layer[1:3, x, 3] = 255
            body[0, 3:5, :3] = shade(colors["face"], 0.78)
            if "belt" in details:
                body[11, :, :3] = shade(colors.get("shoes", primary), 0.66)
                body[11, 3:5, :3] = (205, 159, 87)
            if "star" in details:
                for y, x in ((2, 6), (3, 5), (3, 6), (3, 7), (4, 6)):
                    layer[y, x] = (255, 204, 69, 255)
                layer[3, 6] = (255, 245, 175, 255)
            layer[0, :2] = body[0, :2]
            layer[0, 6:] = body[0, 6:]
        elif side == "back":
            layer[:2] = body[:2]
            layer[2, 1:7] = body[2, 1:7]
            layer[2, 1:7, :3] = shade(primary, 0.79)
    for side in ("left", "right"):
        name = side + "_arm"
        for face in parts[name].faces():
            arm = paint(
                a,
                name,
                face,
                primary,
                lambda y, x: (
                    0.97
                    + 0.14 * (y == 0)
                    - 0.10 * (x == 0)
                    - 0.09 * ((x + y) % 5 == 0)
                    + 0.10 * ((x + y) % 6 == 0)
                ),
            )
            sleeve = block(a, parts, side + "_sleeve", face)
            if face == "bottom":
                arm[:, :, :3] = shade(colors["face"], 0.75)
            elif face != "top":
                arm[10:, :, :3] = colors["face"]
                arm[11, :, :3] = shade(colors["face"], 0.85)
                sleeve[8:10] = arm[8:10]
                sleeve[8, :4, :3] = shade(primary, 0.63)
                sleeve[9, :4, :3] = shade(primary, 0.49)
                sleeve[:2] = arm[:2]


def trousers(a, colors, info):
    parts = get_body_parts()
    lower = colors["bottom"]
    boots = colors["shoes"] if visible(info["shoes"]) else shade(lower, 0.67)
    cargo = "cargo" in info["bottom"].lower()
    for side in ("left", "right"):
        name = side + "_leg"
        for face in parts[name].faces():
            leg = paint(
                a,
                name,
                face,
                lower,
                lambda y, x: (
                    0.94
                    + 0.15 * (x == 1)
                    - 0.13 * (x == 3)
                    + 0.13 * ((y + 2 * x) % 7 == 0)
                    - 0.17 * (y == 6)
                ),
            )
            overlay = block(a, parts, side + "_pants", face)
            if face == "bottom":
                leg[:, :, :3] = shade(boots, 0.5)
            elif face != "top":
                if cargo and face == side:
                    overlay[2:6, 1:] = leg[2:6, 1:]
                    overlay[2, 1:, :3] = shade(lower, 1.38)
                    overlay[3, 2, :3] = shade(lower, 0.5)
                leg[9:, :, :3] = boots
                leg[11, :, :3] = shade(boots, 0.44)
                leg[10, :, :3] = shade(boots, 0.88)
                overlay[9] = leg[9]
                overlay[9, :, :3] = shade(boots, 0.71)
                if face == "front":
                    leg[10, 1:3, :3] = shade(boots, 1.55)


def tailored(image, info, palette, enabled):
    """Change only regions with a supported silhouette and permission."""
    validate_skin(image, "classic")
    colors = {k: rgb(v) for k, v in palette.items()}
    a = np.array(image.convert("RGBA"))
    hat = bool(re.search(HAT, info["headwear"], re.I)) and "hat" in colors
    has_hair = hat or (
        visible(info["hair"])
        and (not visible(info["headwear"]) or "glasses" in info["headwear"].lower())
    )
    covered = re.search(r"helmet|mask|hood|bald", info["hair"] + " " + info["headwear"], re.I)
    has_skirt = re.search(SKIRT, info["bottom"], re.I)
    available = {
        "head": has_hair and not covered,
        "coat": re.search(r"jacket|hoodie|shirt|cardigan|coat|blazer|sweater", info["top"], re.I),
        "legs": has_skirt or re.search(r"pants|trousers|jeans|leggings", info["bottom"], re.I),
    }
    applied = []
    for key, func, swatch in (
        ("head", hair_style, "hair"),
        ("coat", outerwear, "top"),
        ("legs", skirt if has_skirt else trousers, "bottom"),
    ):
        if key not in enabled or not available[key] or swatch not in colors:
            continue
        a[region_mask(key)] = 0
        func(a, colors, info)
        if key == "head":
            on_head(a, colors, info)
        if key == "coat":
            on_coat(a, colors, info)
        applied.append(key)
    result = Image.fromarray(a)
    validate_skin(result, "classic")
    return result, applied
