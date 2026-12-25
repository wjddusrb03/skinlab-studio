"""Layer details and expose independent UV selections for the four editable areas."""

import re

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.details import block, rgb, shade
from src.inference.reference import subject, visible
from src.inference.retouch import region_mask, validate_skin
from src.inference.wardrobe import fill, sample

AREAS = ("head", "coat", "legs", "shoes")


def regions(arm):
    """UV islands, with the bottom three rows and sole of each leg isolated."""
    masks = {name: region_mask(name, arm) for name in AREAS[:-1]}
    shoe = np.zeros_like(masks["legs"])
    for side in ("left", "right"):
        for name in ("leg", "pants"):
            for face, (x, y, u, v) in get_body_parts(arm)[side + "_" + name].faces().items():
                if face != "top":
                    shoe[y if face == "bottom" else v - 3 : v, x:u] = True
    masks["legs"] &= ~shoe
    masks["shoes"] = shoe
    return masks


def assemble(images, choices, arm):
    if len(choices) != len(AREAS):
        raise ValueError("Choose one source for each area")
    for k in set(choices):
        validate_skin(images[k], arm)
    a = np.array(images[choices[0]].convert("RGBA"))
    for mask, k in zip(regions(arm).values(), choices, strict=True):
        a[mask] = np.asarray(images[k].convert("RGBA"))[mask]
    out = Image.fromarray(a)
    validate_skin(out, arm)
    return out


def footwear(image, prior):
    crop, mask = subject(image)
    a = np.asarray(crop.convert("RGB"))
    y = np.arange(mask.shape[0])[:, None] / mask.shape[0]
    # Exclude the dark outline and leather sole at the very bottom of the feet.
    pixels = a[mask & (y >= 0.923) & (y < 0.975)]
    if len(pixels) < 24 or image.info.get("segmentation") == "uncertain":
        return prior
    color = sample(pixels, prior)
    if min(color) > 228 and max(prior) < 160:
        return prior
    return color


def shoes(a, parts, color, text):
    boot = "boot" in text.lower()
    dark = max(color) < 90
    sole = (241, 234, 219) if "white sole" in text.lower() else shade(color, 0.48 if boot else 0.68)
    if dark:
        accent = tuple(int(v) for v in np.minimum(np.array(color) + 31, 255))
    else:
        accent = shade(color, 1.22)
    for side in ("left", "right"):
        for face in ("front", "back", "left", "right", "bottom"):
            leg = block(a, parts, side + "_leg", face)
            over = block(a, parts, side + "_pants", face)
            if face == "bottom":
                fill(leg, slice(None), slice(None), sole, 0.8)
                over[:] = 0
                continue
            over[9:] = 0
            fill(leg, 9, slice(None), color, 0.84 if boot else 0.93)
            fill(leg, 10, slice(None), color, 1.04)
            fill(leg, 11, slice(None), sole)
            if face == "front":
                fill(leg, 9, slice(1, 3), shade(accent, 0.56) if boot else (245, 235, 220))
                fill(leg, 10, slice(1, 3), accent)
                if not boot and min(color) > 195:
                    fill(leg, 9, slice(1, 3), color, 0.72)
            elif face in ("left", "right"):
                fill(leg, 10, slice(1, 3), accent if boot else sole)
            else:
                fill(leg, 10, slice(1, 3), color, 0.73)
            if boot:
                over[9] = leg[9]
            else:
                over[11] = leg[11]


def portrait(a, p, c, info):
    hair = c["hair"]
    desc = info["hair"].lower()
    accessories = info["accessory"].lower()
    front = block(a, p, "head")
    layer = block(a, p, "hat")
    glasses = bool(re.search("glasses|spectacles", accessories + " " + info["headwear"].lower()))
    # Keep the eye whites visible even behind a raised spectacle rim.
    for col in (2, 5):
        fill(front, 5, col, front[5, col, :3], 0.77)
        if not glasses:
            fill(front, 4, col, front[5, col, :3], 0.62)
    if "hat" not in c:
        if re.search("curl|wavy", desc):
            lengths = [4, 3, 2, 3, 2, 1, 3, 4]
        elif "braid" in desc:
            lengths = [4, 2, 1, 1, 1, 1, 2, 4]
        elif re.search("short|cropped", desc):
            lengths = [3, 2, 1, 2, 1, 2, 2, 3]
        else:
            lengths = [4, 3, 2, 1, 2, 3, 2, 4]
        for x, depth in enumerate(lengths):
            for y in range(4):
                layer[y, x] = 0
                if y >= depth:
                    fill(front, y, x, c["face"], 0.87 if y == depth else 1)
                    continue
                level = (1.12, 0.95, 0.72, 1.07)[(x + 2 * y) % 4]
                fill(front, y, x, hair, 0.8)
                fill(layer, y, x, hair, level)
        if "braid" in desc or "curly" in desc:
            for side in ("left", "right", "back"):
                part = block(a, p, "hat", side)
                for x in range(0, 8, 2):
                    for y in range(1, 7):
                        col = x + (y % 2)
                        if glasses and y in (4, 5, 6) and side != "back":
                            continue
                        fill(part, y, col, hair, 0.72 if y % 2 else 1.12)
    if "beret" in info["headwear"].lower() and "hat" in c:
        for x, depth in enumerate([3, 3, 3, 2, 2, 2, 2, 2]):
            fill(layer, depth - 1, x, c["hat"], 0.66)
            fill(layer, depth, x, hair, 0.88)
        fill(layer, 3, slice(5, 8), hair, 0.74)
        fill(layer, 0, slice(2, 5), c["hat"], 1.2)
    if "earring" in accessories:
        for x in (0, 7):
            fill(layer, 6, x, (237, 181, 73))
    if re.search(r"\b(beard|goatee|mustache)\b", accessories):
        beard = hair if max(hair) < 190 else shade(c["face"], 0.44)
        if "beard" in accessories:
            for x in (0, 1, 6, 7):
                if not glasses:
                    fill(front, 6, x, beard, 0.85)
            fill(front, 7, slice(None), beard, 0.79)
        if "goatee" in accessories:
            fill(front, 7, slice(2, 6), beard, 0.72)
        if "mustache" in accessories or "beard" in accessories:
            fill(front, 6, slice(3, 5), beard, 1.08)


def tailor(a, p, c, info):
    top = info["top"].lower()
    body = block(a, p, "body")
    over = block(a, p, "jacket")
    color = c["top"]
    if "varsity" in top:
        for x in (1, 6):
            fill(over, 7, x, c["sleeve"], 0.92)
            fill(over, 8, x, c["top"], 0.75)
        for side in ("left", "right"):
            for face in ("front", "back", "left", "right"):
                sleeve = block(a, p, side + "_sleeve", face)
                fill(sleeve, 8, slice(None), c["sleeve"], 0.94)
        for y in (3, 5, 7, 9):
            fill(over, y, 5, c["sleeve"], 0.86)
    if "sweater" in top:
        for x in range(8):
            fill(over, 10, x, color, 0.76 if x % 2 else 0.93)
        for x in (2, 5):
            fill(body, 0, x, color, 0.72)
        if re.search("zigzag|chevron", top):
            trim = (233, 228, 207) if "white" in top else shade(color, 1.5)
            for x in range(8):
                fill(over, 3 + (x % 4 in (1, 2)), x, trim)
    if re.search("jacket|cardigan|hood|vest", top) and "varsity" not in top:
        for x in (0, 7):
            if not over[7, x, 3]:
                fill(over, 7, x, color, 0.62)
                fill(over, slice(8, 10), x, color, 1.09)
    if "yellow trim" in top:
        for x in (1, 6):
            fill(over, slice(2, 9), x, (233, 177, 52))
    if (
        "coat" in top
        and "button" not in top
        and np.linalg.norm(np.subtract(c["top"], c["inner"])) > 100
    ):
        fill(body, slice(1, 11), slice(3, 5), c["inner"])
        for x in (0, 6):
            fill(over, slice(7, 10), slice(x, x + 2), c["inner"], 1.25)
            fill(over, 7, slice(x, x + 2), c["inner"], 0.82)
    if "coat" in top and "button" in top:
        for side in ("left", "right"):
            fill(block(a, p, side + "_sleeve", "front"), 8, 1, (210, 157, 61))
        for x in (0, 7):
            fill(over, 8, x, color, 1.5)
            fill(over, 9, x, color, 0.65)
    if "scarf" in c:
        fill(over, slice(2, 6), 5, c["scarf"], 0.87)
        fill(over, 6, 6, c["scarf"], 1.1)


def leg_detail(a, parts, colors, info):
    label = info["bottom"].lower()
    if not re.search("jeans|pants|trousers|slacks", label):
        return
    color = colors["bottom"]
    for side in ("left", "right"):
        outer = 3 if side == "left" else 0
        leg = block(a, parts, side + "_leg")
        fill(leg, 6, slice(None), color, 0.91)
        fill(leg, 5, outer, color, 0.73)
        fill(leg, 6, 2 if outer else 1, color, 1.12)
        fill(leg, 8, slice(None), color, 0.8)
        fill(leg, 8, outer, color, 1.1)
        if "cargo" in label:
            pocket = block(a, parts, side + "_pants")
            cols = slice(2, 4) if outer else slice(0, 2)
            fill(pocket, 2, cols, color, 1.39)
            fill(pocket, slice(3, 5), cols, color, 0.72)


def enhance(base, arm, image, info, profile):
    """Keep the exact atlas outside regions supported by the existing renderer."""
    validate_skin(base, arm)
    a = np.array(base.convert("RGBA"))
    parts = get_body_parts(arm)
    colors = {key: rgb(v) for key, v in profile["colors"].items()}
    supported = profile["regions"]
    if "head" in supported:
        portrait(a, parts, colors, info)
    if "coat" in supported:
        tailor(a, parts, colors, info)
    if "legs" in supported:
        leg_detail(a, parts, colors, info)
    if (
        "legs" in supported
        and visible(info["shoes"])
        and re.search("boot|sneaker|trainer|shoe", info["shoes"], re.I)
    ):
        color = footwear(image, colors["shoes"])
        shoes(a, parts, color, info["shoes"])
    result = Image.fromarray(a)
    validate_skin(result, arm)
    return result
