"""Transfer layered garment colors from an isolated reference to a selected atlas."""

from collections import Counter
import re

import numpy as np
from PIL import Image, ImageColor

from src.data.skin_arms import convert_arms
from src.data.skin_format import get_body_parts
from src.inference.accessories import HAT, SKIRT, on_coat, on_head, skirt
from src.inference.details import block, shade
from src.inference.reference import layout, palette, subject, visible
from src.inference.reference_style import hair_style, outerwear, trousers
from src.inference.retouch import region_mask, validate_skin

PARTS = get_body_parts()
HATS = HAT + r"|\bberet\b"
SHIRTS = r"\b(?:jacket|hoodie|sweater|sweatshirt|coat|shirt|cardigan|blazer|vest|pullover|jumper|top|jersey|waistcoat|hooded)\b"
LEGS = r"\b(?:pants|jeans|trousers|leggings|chinos|slacks|joggers)\b"
ANCHORS = {
    "black": (37, 32, 40),
    "brown": (95, 52, 34),
    "red": (177, 39, 49),
    "ginger": (189, 81, 31),
    "white": (228, 223, 218),
    "blond": (224, 190, 132),
    "gold": (227, 163, 49),
    "gray": (147, 140, 148),
    "silver": (190, 188, 198),
    "blue": (45, 100, 181),
    "teal": (28, 146, 146),
    "navy": (38, 47, 68),
    "yellow": (239, 179, 38),
    "green": (45, 99, 65),
    "orange": (211, 94, 29),
    "purple": (114, 55, 157),
    "pink": (224, 120, 161),
    "beige": (231, 213, 185),
    "tan": (182, 132, 85),
    "khaki": (187, 146, 96),
}


def hint(text):
    for word in re.findall("[a-z]+", text.lower()):
        key = {"grey": "gray", "blonde": "blond", "aqua": "teal", "cream": "beige"}.get(word, word)
        if key in ANCHORS:
            return ANCHORS[key]
    return None


def to_hex(c):
    return "#%02X%02X%02X" % tuple(c)


def sample(pixels, fallback, anchor=None):
    """Use frequent measured colors. A description can disambiguate multiple clusters."""
    if len(pixels) < 4:
        return fallback
    bins = pixels.astype(np.int32) // 24
    idx = bins[:, 0] * 121 + bins[:, 1] * 11 + bins[:, 2]
    counts = Counter(idx.tolist()).most_common(30)
    options = []
    for code, n in counts:
        if n < max(3, 0.012 * len(pixels)):
            continue
        color = np.median(pixels[idx == code], axis=0).astype(int)
        score = np.log(n)
        if anchor is not None:
            score -= np.linalg.norm(color - anchor) / 38
        options.append((score, tuple(int(x) for x in color)))
    return max(options)[1] if options else fallback


def extract(image, info):
    """Sample the interior of the silhouette, keeping separate sleeve and shirt swatches."""
    parts, (head, waist) = layout(image, info["framing"])
    base = palette(parts, info)
    colors = {k: ImageColor.getrgb(v) for k, v in base.items()}
    crop, mask = subject(image)
    arr = np.asarray(crop.convert("RGB"))
    h, w = mask.shape

    def pixels(y0, y1, ranges, relative=True):
        values = []
        for y in range(max(0, int(y0 * h)), min(h, int(y1 * h))):
            cols = np.flatnonzero(mask[y])
            if len(cols) < 4:
                continue
            start, end = (int(cols[0]), int(cols[-1]) + 1) if relative else (0, w)
            for a, b in ranges:
                left = start + round(a * (end - start))
                right = start + round(b * (end - start))
                strip = arr[y, left:right]
                # White shirts and socks can be absent from a color mask. Keep interior highlights.
                keep = mask[y, left:right] | (strip.min(axis=-1) > 207)
                values.extend(strip[keep])
        return np.array(values, dtype=np.uint8).reshape(-1, 3)

    mid = [(0.31, 0.69)]
    face = pixels(head * 0.40, head * 0.95, [(0.26, 0.79)])
    if len(face):
        red, green, blue = face.astype(int).T
        warm = face[
            (red > 65)
            & (red > green + 7)
            & (green > blue + 3)
            & (green > red * 0.39)
            & (blue > red * 0.18)
        ]
        if len(warm) > 0.075 * len(face):
            colors["face"] = sample(warm, colors["face"])
    hat = bool(re.search(HATS, info["headwear"], re.I))
    if hat:
        colors["hat"] = sample(
            pixels(0, head * 0.42, mid), colors.get("hat", colors["hair"]), hint(info["headwear"])
        )
    hairzone = pixels(
        head * 0.32 if hat else 0.001,
        head * 0.81 if hat else head * 0.53,
        [(0.06, 0.26), (0.74, 0.94)] if hat else [(0.11, 0.89)],
    )
    hair_hint = hint(info["hair"])
    if hair_hint is not None:
        colors["hair"] = sample(hairzone, colors["hair"], hair_hint)
        if hat and np.linalg.norm(np.subtract(colors["hair"], hair_hint)) > 125:
            colors["hair"] = hair_hint
    if "coat" in parts:
        full = info["framing"] == "full"
        lo, hi = (max(0.225, head + 0.04), 0.44) if full else (head + 0.14 * (1 - head), 0.78)
        inner = pixels(lo, hi, [(0.466, 0.534)])
        outer = pixels(lo, hi, [(0.26, 0.355), (0.645, 0.74)])
        sleeve = pixels(lo + 0.03, hi, [(0.06, 0.16), (0.84, 0.94)])
        colors["top"] = sample(outer, colors["top"], hint(info["top"]))
        colors["inner"] = sample(inner, colors["inner"], hint(info["inner"]))
        colors["sleeve"] = sample(sleeve, colors["top"])
        upper = info["top"].lower()
        if "strip" in upper:
            group = pixels(lo, hi, [(0.12, 0.88)])
            contrast = group[np.linalg.norm(group.astype(float) - colors["top"], axis=1) > 92]
            if len(contrast) > 0.13 * len(group):
                colors["stripe"] = sample(contrast, colors["sleeve"])
        if "scarf" in info["accessory"].lower():
            scarf = pixels(head, lo + 0.07, [(0.19, 0.81)])
            colors["scarf"] = sample(scarf, colors["top"], hint(info["accessory"]))
    if "legs" in parts:
        is_skirt = bool(re.search(SKIRT, info["bottom"], re.I))
        lower = (
            pixels(0.43, 0.68, mid)
            if is_skirt
            else pixels(0.585, 0.806, [(0.26, 0.46), (0.54, 0.74)])
        )
        colors["bottom"] = sample(lower, colors["bottom"], hint(info["bottom"]))
        shoes = pixels(0.925, 0.988, [(0.08, 0.43), (0.57, 0.92)])
        colors["shoes"] = sample(shoes, colors["shoes"], hint(info["shoes"]))
        if is_skirt:
            colors["stockings"] = sample(
                pixels(0.695, 0.83, [(0.14, 0.41), (0.59, 0.86)]), colors["stockings"]
            )
    return colors


def textile(tile, color, side):
    """A few stable shade steps for legible low resolution folds."""
    y, x = np.indices(tile.shape[:2])
    levels = 0.97 + 0.10 * (y < 2) - 0.12 * (x == 0) - 0.07 * (x == tile.shape[1] - 1)
    levels += 0.07 * ((x + 2 * y) % 7 == 2) - 0.06 * ((2 * x + y) % 5 == 1)
    if side == "top":
        levels += 0.07
    tile[:, :, :3] = np.clip(np.rint(levels[..., None] * color), 0, 255).astype(np.uint8)
    tile[:, :, 3] = 255


def fill(tile, rows, cols, color, factor=1):
    tile[rows, cols] = (*shade(color, factor), 255)


def outfit(a, c, info):
    top = info["top"].lower()
    vest = "vest" in top or "waistcoat" in top
    varsity = "varsity" in top or ("jacket" in top and " and " in top)
    hoodie = "hood" in top
    front_open = bool(re.search("vest|waistcoat|jacket|cardigan|blazer|zip|hood", top)) and (
        visible(info["inner"]) or np.linalg.norm(np.subtract(c["top"], c["inner"])) > 80
    )
    layered = info.copy()
    layered["inner"] = "shirt" if front_open else "unknown"
    layered["top"] = "jacket" if front_open else "sweater"
    outerwear(a, c, layered)
    for side in ("left", "right"):
        for face in PARTS[side + "_arm"].faces():
            arm = block(a, PARTS, side + "_arm", face)
            over = block(a, PARTS, side + "_sleeve", face)
            if face == "bottom":
                continue
            sleeve = c["sleeve"] if vest or varsity else c["top"]
            if vest and max(sleeve) < 100 and min(c["inner"]) > 155:
                sleeve = c["inner"]
            area = arm if face == "top" else arm[:10]
            textile(area, sleeve, face)
            over[:] = 0
            if face == "top":
                over[:] = arm
                continue
            over[:2] = arm[:2]
            cuff = c["top"] if varsity else sleeve
            fill(over, 8, slice(None), cuff, 0.86)
            fill(over, 9, slice(None), cuff, 0.61)
            if varsity:
                fill(over, 7, slice(None), cuff)
            if "stripe" in c:
                fill(arm, slice(4, 7), slice(None), c["stripe"])
                fill(arm, 6, slice(None), c["stripe"], 0.83)
    for side in ("front", "left", "right", "back"):
        base = block(a, PARTS, "body", side)
        layer = block(a, PARTS, "jacket", side)
        if "stripe" in c:
            fill(base, slice(4, 7), slice(None), c["stripe"])
            fill(base, 6, slice(None), c["stripe"], 0.83)
        if vest:
            for row in (3, 6, 9):
                fill(layer, row, slice(None), c["top"], 0.74)
    layer = block(a, PARTS, "jacket")
    body = block(a, PARTS, "body")
    if front_open:
        width = 2 if vest or varsity or hoodie else 4
        left = (8 - width) // 2
        right = 8 - left
        for x in range(1, 7):
            layer[1:11, x] = 0
            for y in range(1, 11):
                if left <= x < right:
                    fill(body, y, x, c["inner"], 0.9 if y > 8 else 1)
                else:
                    fill(body, y, x, c["top"], 0.78 if x in (left - 1, right) else 1.03)
                    if vest and y in (3, 6, 9):
                        fill(layer, y, x, c["top"], 0.76)
        for x in (left - 1, right):
            fill(layer, slice(1, 11), x, c["top"], 0.73)
            fill(layer, 1, x, c["top"], 1.28)
        if varsity:
            for row in (3, 5, 7, 9):
                fill(layer, row, left - 1, c["sleeve"])
            fill(layer, 9, slice(0, 2), c["sleeve"], 0.87)
            fill(layer, 9, slice(6, 8), c["sleeve"], 0.87)
    if "button" in top and not front_open:
        for row in (4, 7, 9):
            for x in (2, 5):
                fill(layer, row, x, (221, 169, 79))
    if hoodie:
        for x in (1, 6):
            fill(layer, slice(1, 4), x, (245, 227, 199))
        back = block(a, PARTS, "jacket", "back")
        for j in range(3):
            fill(back, j + 1, slice(j, 8 - j), c["top"], 0.84 - 0.08 * j)
    if "scarf" in c:
        for side in ("front", "left", "right", "back"):
            piece = block(a, PARTS, "jacket", side)
            fill(piece, 0, slice(None), c["scarf"], 1.1)
            fill(piece, 1, slice(None), c["scarf"], 0.88)
        fill(layer, slice(1, 5), 6, c["scarf"])
        fill(layer, 5, 6, c["scarf"], 0.76)
    if re.search("braid|long hair", info["hair"], re.I):
        on_coat(a, c, dict(info, top="", hair="long hair"))
        if "braid" in info["hair"].lower():
            for x in (0, 7):
                for y in range(7):
                    fill(layer, y, x, c["hair"], 1 if y % 2 == 0 else 0.72)


def variants(skin, arm, image, info, *, colors=None):
    """Apply a coat only or all supported areas. Copy only intended UV islands back."""
    validate_skin(skin, arm)
    c = extract(image, info) if colors is None else dict(colors)
    source = convert_arms(skin, arm, "classic")
    atlas = np.array(source)
    enabled = []
    if "top" in c and re.search(SHIRTS, info["top"], re.I):
        atlas[region_mask("coat")] = 0
        outfit(atlas, c, info)
        enabled.append("coat")

    def copy_back(regions):
        result = np.array(skin.convert("RGBA"))
        mapped = np.asarray(convert_arms(Image.fromarray(atlas), "classic", arm))
        for region in regions:
            mask = region_mask(region, arm)
            result[mask] = mapped[mask]
        out = Image.fromarray(result)
        validate_skin(out, arm)
        return out

    options = {}
    if enabled:
        options["coat"] = copy_back(enabled)
    if visible(info["hair"]) and not re.search(
        "mask|helmet|hood|bald", info["headwear"] + " " + info["hair"], re.I
    ):
        atlas[region_mask("head")] = 0
        hair_style(atlas, c, info)
        on_head(atlas, c, info)
        if "beret" in info["headwear"].lower() and "hat" in c:
            hat = block(atlas, PARTS, "hat")
            fill(hat, 1, slice(None), c["hat"])
            fill(hat, 2, slice(0, 3), c["hat"], 0.81)
        if "glasses" in info["accessory"].lower() and hint(info["accessory"]) in (
            ANCHORS["blue"],
            ANCHORS["teal"],
        ):
            for side in ("front", "left", "right"):
                piece = block(atlas, PARTS, "hat", side)
                ink = np.all(piece[:, :, :3] == (44, 35, 39), axis=2)
                piece[ink, :3] = shade(hint(info["accessory"]), 0.8)
        enabled.append("head")
    if "bottom" in c and (
        re.search(LEGS, info["bottom"], re.I) or re.search(SKIRT, info["bottom"], re.I)
    ):
        atlas[region_mask("legs")] = 0
        edit = skirt if re.search(SKIRT, info["bottom"], re.I) else trousers
        edit(atlas, c, info)
        enabled.append("legs")
    if any(k != "coat" for k in enabled):
        options["full"] = copy_back(enabled)
    return options, dict(colors={k: to_hex(v) for k, v in c.items()}, regions=enabled)
