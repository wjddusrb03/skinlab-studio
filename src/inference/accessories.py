"""Small raised details for recognized clothing, hair and eyewear."""

import re

from src.inference.reference import visible

from src.data.skin_format import get_body_parts
from src.inference.details import block, shade

HAT = r"\b(?:hat|cap|beanie)\b"
SKIRT = r"\b(?:skirt|dress)\b"


def on_head(a, colors, info):
    parts = get_body_parts()
    hat = colors.get("hat")
    if hat is not None:
        knit = "beanie" in info["headwear"].lower()
        for side in ("front", "back", "left", "right", "top"):
            tile = block(a, parts, "hat", side)
            height = 3 if side == "front" else 4
            for j in range(8 if side == "top" else height):
                for k in range(8):
                    value = 1.06 - 0.14 * (k % 3 == 0) - 0.12 * (j == height - 1 and side != "top")
                    tile[j, k] = (*shade(hat, value), 255)
            if not knit and side == "front":
                tile[2, :, :3] = shade(hat, 0.65)
                tile[1, 3:5, :3] = shade(hat, 1.55)
            if not knit and side == "back":
                tile[3, 2:6, :3] = shade(colors["hair"], 0.67)
    accessory = (info["accessory"] + " " + info["headwear"]).lower()
    if re.search(r"\b(?:eye)?glasses\b|spectacles", accessory):
        frame = (167, 37, 28) if "red" in accessory else (44, 35, 39)
        outer = block(a, parts, "hat")
        for j, row in enumerate([".##..##.", "#..##..#", ".##..##."]):
            for k, code in enumerate(row):
                if code == "#":
                    outer[j + 4, k] = (*frame, 255)
        for side in ("left", "right"):
            tile = block(a, parts, "hat", side)
            start = 0 if side == "left" else 4
            tile[5, start : start + 4] = (*frame, 255)


def on_coat(a, colors, info):
    parts = get_body_parts()
    if re.search(r"\blong\b", info["hair"], re.I) and not re.search(
        "hood|helmet", info["headwear"], re.I
    ):
        hair = colors["hair"]
        back = block(a, parts, "jacket", "back")
        for x, height in enumerate([5, 8, 7, 10, 9, 7, 8, 5]):
            for y in range(height):
                level = 0.93 + 0.12 * (x in (2, 5)) - 0.16 * (y == height - 1) - 0.11 * (x % 3 == 0)
                back[y, x] = (*shade(hair, level), 255)
        front = block(a, parts, "jacket")
        for x in (0, 7):
            front[:5, x] = (*shade(hair, 0.92), 255)
            front[5, x] = (*shade(hair, 0.74), 255)
    if "hoodie" in info["top"].lower():
        front = block(a, parts, "jacket")
        front[1:4, 2] = (227, 217, 197, 255)
        front[1:4, 5] = (227, 217, 197, 255)
        front[7, 2:6] = (*shade(colors["top"], 1.25), 255)
        front[8:10, 1:7] = (*shade(colors["top"], 0.91), 255)
    if "stripe" in info["top"].lower():
        for side in ("left", "right"):
            tile = block(a, parts, side + "_sleeve", side)
            tile[:8, 1:3] = (247, 233, 205, 255)


def skirt(a, colors, info):
    parts = get_body_parts()
    fabric = colors["bottom"]
    sock = colors.get("stockings", colors["face"])
    shoe = colors["shoes"] if visible(info["shoes"]) else shade(fabric, 0.45)
    lower = info["bottom"].lower()
    continues = (
        "knee" in colors and max(abs(int(a) - int(b)) for a, b in zip(fabric, colors["knee"])) < 36
    )
    length = (
        7
        if (
            re.search(r"long|midi|maxi|knee", lower)
            or (continues and not re.search("short|mini", lower))
        )
        else 4
    )
    for side in ("left", "right"):
        name = side + "_leg"
        for face in parts[name].faces():
            leg = block(a, parts, name, face)
            overlay = block(a, parts, side + "_pants", face)
            leg[:] = (*colors["face"], 255)
            if face in ("bottom", "top"):
                leg[:] = (*shade(shoe, 0.55), 255) if face == "bottom" else (*fabric, 255)
                continue
            leg[length:7, :, :3] = sock if max(sock) < 135 else colors["face"]
            leg[7:10, :, :3] = sock
            leg[7, :, :3] = shade(sock, 0.87)
            leg[10:, :, :3] = shoe
            leg[11, :, :3] = shade(shoe, 0.61)
            overlay[10, :, :] = leg[10]
            for x in range(4):
                for y in range(length):
                    level = (0.81, 1.06, 1.17, 0.96)[x] - 0.12 * (y == length - 1)
                    leg[y, x, :3] = shade(fabric, level)
            overlay[:length] = leg[:length]
