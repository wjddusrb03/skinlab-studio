"""Optional garment and hair details for illustrated human references.

Use only explicit, visible features in the editable description. The renderer
has no character-name lookup and works with both supported arm widths.
"""

import re

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.details import block
from src.inference.reference import subject
from src.inference.retouch import validate_skin
from src.inference.wardrobe import fill

SIDES = ("front", "back", "left", "right")
ALL = slice(None)
GOLD = (220, 181, 99)
DARK = (45, 41, 51)
IVORY = (245, 237, 223)


def swatches(image, info, colors):
    """Look for fabric below a hem or in the opening of a dark overcoat."""
    c = colors.copy()
    if info["framing"] != "full":
        return c
    garment = info["top"].lower()
    lower = info["bottom"].lower()
    dress = "long open" in garment and "dress" in lower
    tights = "dark tights" in lower and "stockings" in c
    washed = "dark" in lower and "pants" in lower and min(c.get("bottom", (0,))) > 200
    if not (dress or tights or washed):
        return c
    crop, mask = subject(image)
    pixels = np.asarray(crop.convert("RGB"))
    y = np.arange(mask.shape[0])[:, None] / mask.shape[0]
    if dress:
        cloth = pixels[mask & (y > 0.31) & (y < 0.70) & (pixels.min(2) > 173)]
        if len(cloth) > 100:
            c["inner"] = c["bottom"] = tuple(np.median(cloth, axis=0).astype(int))
    if washed or tights:
        cloth = pixels[mask & (y > 0.69) & (y < 0.795) & (pixels.max(2) < 133)]
        if len(cloth) > 50:
            c["stockings" if tights else "bottom"] = tuple(np.median(cloth, axis=0).astype(int))
    return c


def hair_details(a, p, c, info):
    style = info["hair"].lower()
    accessory = (info["accessory"] + " " + info["headwear"]).lower()
    hair, skin = c["hair"], c["face"]
    front, outer = block(a, p, "head"), block(a, p, "hat")
    blind = "blindfold" in accessory
    if blind:
        depths = [4, 3, 3, 4, 3, 4, 3, 4]
    elif "center part" in style:
        depths = [6, 3, 2, 1, 1, 2, 3, 6]
    elif "side part" in style:
        depths = [6, 4, 3, 2, 1, 2, 3, 6]
    elif "blunt bangs" in style:
        depths = [6, 3, 4, 3, 3, 4, 3, 6]
    elif "spiky" in style:
        depths = [3, 2, 3, 2, 4, 2, 3, 4] if "bang" in style else [3, 2, 1, 2, 1, 2, 2, 3]
    else:
        return []
    if (
        re.search("glasses|spectacles|helmet|mask|beard|goatee|mustache|moustache", accessory)
        or "hat" in c
    ):
        return []
    for x, depth in enumerate(depths):
        for y in range(6):
            if y >= 4 and x not in (0, 7):
                continue
            outer[y, x] = 0
            if y >= depth:
                fill(front, y, x, skin, 0.94 if y == depth and y < 4 else 1.0)
                continue
            light = (0.90, 1.05, 0.97, 0.86, 1.02, 1.04, 0.88, 0.96)[x]
            if y == depth - 1:
                light *= 0.8
            if y == 1 and x in (1, 2, 5):
                light += 0.17
            fill(front, y, x, hair, light)
            if y < depth - 1 or x in (0, 7) or (x + y) % 3 == 1:
                fill(outer, y, x, hair, light)
    if "undercut" in style:
        for side in ("left", "right", "back"):
            for part in ("head", "hat"):
                tile = block(a, p, part, side)
                for y in range(4, 8):
                    for x in range(8):
                        if tile[y, x, 3]:
                            fill(tile, y, x, DARK, 0.86 + 0.16 * ((x + 2 * y) % 3))
    if blind:
        for side in SIDES:
            band = block(a, p, "hat", side)
            for y in (4, 5):
                for x in range(8):
                    fill(
                        band,
                        y,
                        x,
                        (47, 46, 56),
                        (0.84 if y == 5 else 1.11) + 0.09 * (x in (2, 3, 4)),
                    )
        fill(front, 4, ALL, DARK)
        fill(front, 5, ALL, DARK)
        for x in (1, 6):
            fill(front, 6, x, skin, 0.98)
        fill(front, 6, slice(3, 5), skin, 0.82)
        fill(outer, 2, 1, hair, 0.81)
        fill(outer, 1, 6, hair, 0.9)
        fill(outer, 3, 3, hair, 0.86)
    else:
        iris = next(
            (
                color
                for word, color in (
                    ("green", (49, 139, 125)),
                    ("purple", (132, 75, 175)),
                    ("red", (157, 65, 48)),
                    ("brown", (120, 68, 49)),
                )
                if word in info["eyes"].lower()
            ),
            None,
        )
        for x, step in ((2, -1), (5, 1)):
            if iris:
                fill(front, 4, x, iris, 0.39)
                fill(front, 5, x, iris)
            fill(front, 4, x + step, DARK, 0.92 if "spiky" not in style else 1.24)
            if "spiky" in style:
                fill(front, 6, x + step, skin, 0.98)
            if "red earring" in accessory:
                fill(outer, 6, x + 2 * step, (178, 39, 51))
    return ["blindfold" if blind else "fringe"]


def dress_hem(a, p, c, info):
    kind = info["bottom"].lower()
    top = info["top"].lower()
    long = "long open" in top and "dress" in kind
    edged = "gold trim" in top and "skirt" in kind
    if not (long or edged):
        return []
    for side in ("left", "right"):
        for plane in SIDES:
            skirt = block(a, p, side + "_pants", plane)
            base = block(a, p, side + "_leg", plane)
            offset = 4 if side == "left" else 0
            if long:
                for y in range(9):
                    for x in range(4):
                        column = offset + x
                        inner = plane == "front" and 2 <= column <= 5
                        fabric = c["bottom" if inner else "top"]
                        level = (0.88, 1.04, 1.0, 0.83)[x] * (0.82 if y == 8 else 1)
                        fill(base, y, x, fabric, level)
                        fill(skirt, y, x, fabric, level)
            if edged:
                for y in range(3, 9):
                    for x in range(4):
                        fill(
                            base,
                            y,
                            x,
                            c["stockings"],
                            (0.82, 0.97, 1.07, 0.86)[x] * (0.84 if y == 3 else 1.0),
                        )
                    skirt[y] = 0
                fill(skirt, 2, ALL, GOLD)
    return ["long coat" if long else "gold hem"]


def garment_details(a, p, c, info):
    top = info["top"].lower()
    extras = info["accessory"].lower()
    hair = info["hair"].lower()
    cloth = c["top"]
    base = block(a, p, "body")
    front = block(a, p, "jacket")
    tags = []
    if "gold trim" in top:
        tags.append("gold trim")
        for x in (1, 6):
            fill(front, slice(0, 8), x, GOLD)
            fill(front, 7, x, GOLD, 0.78)
        if "striped" in info["inner"].lower():
            for y in range(8):
                fill(front, y, slice(2, 6), c["inner"] if y in (2, 4, 6) else cloth)
        for side in SIDES:
            panel = block(a, p, "jacket", side)
            fill(panel, 0, ALL, GOLD, 0.91)
            fill(panel, 8, ALL, (52, 54, 66))
            fill(panel, 11, ALL, cloth, 0.94)
        fill(front, 8, slice(3, 5), IVORY, 0.86)
        fill(front, 0, 3, (174, 41, 54))
        for arm in ("left", "right"):
            for side in SIDES:
                sleeve = block(a, p, arm + "_sleeve", side)
                for y in (3, 8):
                    fill(sleeve, y, ALL, GOLD)
                fill(sleeve, 9, ALL, cloth, 0.9)
    if re.search("twin[- ]?tails", hair) and "hair" in c:
        tags.append("twin tails")
        for x in (0, 7):
            fill(front, slice(0, 6), x, c["hair"], 0.83)
            fill(front, 6, x, c["hair"], 0.71)
            back = block(a, p, "jacket", "back")
            fill(back, slice(0, 8), x, c["hair"], 0.85)
            fill(back, slice(0, 6), 1 if x == 0 else 6, c["hair"], 1.03)
    if "long open" in top and "dress" in info["bottom"].lower():
        tags.append("open coat")
        front[:] = 0
        for x in range(1, 7):
            fill(
                front,
                ALL,
                x,
                cloth if x in (1, 6) else c["inner"],
                0.83 if x in (1, 6) else 1.0 - 0.08 * (x % 2),
            )
        fill(front, 5, slice(2, 6), c["inner"], 0.68)
        fill(front, 0, slice(2, 6), IVORY, 0.87)
        fill(front, 1, 4, (118, 103, 98))
        if "long" in hair:
            back = block(a, p, "jacket", "back")
            for x, n in enumerate((5, 10, 9, 12, 11, 9, 8, 5)):
                for y in range(n):
                    fill(
                        back,
                        y,
                        x,
                        c["hair"],
                        (0.77, 1.07, 1.0, 0.88)[x % 4] * (0.8 if y == n - 1 else 1),
                    )
            for x in (0, 7):
                fill(front, slice(0, 6), x, c["hair"], 0.83)
                fill(front, slice(3, 7), 1 if x == 0 else 6, c["hair"], 0.96)
    if "white lapels" in top:
        tags.append("lapels")
        for x in (1, 6):
            fill(front, 0, x, IVORY)
            fill(front, 1, x, IVORY, 0.9)
            fill(front, 2, 2 if x == 1 else 5, IVORY)
        fill(front, slice(0, 9), 4, IVORY, 0.87)
        for y in (2, 5, 7):
            fill(front, y, 3, IVORY, 0.75)
        for side in ("left", "right"):
            for plane in SIDES:
                tile = block(a, p, side + "_sleeve", plane)
                fill(tile, slice(7, 10), ALL, IVORY, 0.86)
                fill(tile, 8, ALL, IVORY)
    if "white sash" in extras:
        fill(front, slice(9, 11), ALL, IVORY, 0.96)
        fill(front, 10, ALL, IVORY, 0.78)
    if "diagonal strap" in extras:
        tags.append("strap")
        for y in range(9):
            x = min(7, round(7 * y / 8))
            fill(front, y, 7 - x, DARK)
            fill(block(a, p, "jacket", "back"), y, x, DARK)
        fill(front, 5, 3, IVORY, 0.67)
    if "red hood" in top:
        tags.append("contrast hood")
        red = (180, 59, 62)
        for side in SIDES:
            tile = block(a, p, "jacket", side)
            fill(tile, 0, ALL, red, 1.09)
            fill(tile, 1, ALL, red, 0.85)
        for arm in ("left", "right"):
            for side in SIDES:
                fill(block(a, p, arm + "_sleeve", side), 9, ALL, red, 0.95)
        front[2:5] = 0
        for y in (2, 3, 4):
            fill(base, y, slice(1, 7), cloth, 0.94)
        fill(front, 2, slice(1, 7), red, 0.92)
        fill(front, 3, slice(2, 5), red, 0.77)
        fill(front, 2, 4, GOLD)
        fill(front, 3, 6, GOLD)
        fill(block(a, p, "jacket", "back"), 2, slice(1, 7), red)
        fill(block(a, p, "jacket", "back"), 3, slice(2, 6), red, 0.78)
    if "single row" in top and "button" in top:
        tags.append("single row buttons")
        front[1:] = 0
        fill(base, slice(1, 10), 4, cloth, 0.81)
        for y in (2, 5, 8):
            fill(front, y, 4, GOLD)
        fill(front, 0, slice(3, 5), IVORY, 0.94)
        fill(front, 10, ALL, DARK, 0.8)
        for x in (1, 6):
            fill(front, 10, x, (100, 67, 40))
        for arm in ("left", "right"):
            for side in SIDES:
                fill(block(a, p, arm + "_sleeve", side), 9, ALL, IVORY)
    if "high collar" in top:
        tags.append("high collar")
        for side in SIDES:
            collar = block(a, p, "jacket", side)
            fill(collar, 0, ALL, cloth, 1.27)
            fill(collar, 1, ALL, cloth, 0.80)
        fill(front, slice(0, 11), 3, cloth, 0.76)
        fill(front, slice(0, 10), 4, cloth, 1.11)
    return tags


def accent(skin, arm, c, info, regions):
    a = np.array(skin.convert("RGBA"))
    p = get_body_parts(arm)
    tags = []
    if "head" in regions:
        tags += hair_details(a, p, c, info)
    if "coat" in regions:
        tags += garment_details(a, p, c, info)
    if "legs" in regions and "coat" in regions:
        tags += dress_hem(a, p, c, info)
    if tags and "legs" in regions and "shoe" in info["shoes"].lower() and max(c["shoes"]) < 90:
        for side in ("left", "right"):
            fill(block(a, p, side + "_leg"), 9, slice(1, 3), c["shoes"], 1.08)
    out = Image.fromarray(a)
    validate_skin(out, arm)
    return out, tags
