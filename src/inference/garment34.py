"""Read garment proportions from a reference and tailor a protected torso and sleeves."""

import re

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.details import block, rgb, shade
from src.inference.reference import layout, subject, visible
from src.inference.retouch import region_mask, validate_skin
from src.inference.wardrobe import fill

SIDES = ("front", "right", "back", "left")
ALL = slice(None)


def garment_masks(arm):
    """Disjoint UV islands. Keep the last two rows and the sole of both hands."""
    p = get_body_parts(arm)
    torso = np.zeros((64, 64), dtype=bool)
    for name in ("body", "jacket"):
        for side in p[name].faces():
            block(torso, p, name, side)[:] = True
    sleeves = region_mask("coat", arm) & ~torso
    for hand in ("left", "right"):
        for suffix in ("_sleeve", "_arm"):
            key = hand + suffix
            block(sleeves, p, key, "bottom")[:] = False
            for side in SIDES:
                block(sleeves, p, key, side)[10:] = False
    return torso, sleeves


def spans(mark, min_length):
    cuts = np.flatnonzero(np.diff(np.r_[False, mark, False].astype(int)))
    return [(int(i), int(j)) for i, j in cuts.reshape(-1, 2) if j - i >= min_length]


def measure(image, info, c):
    """Detect sustained colour bands instead of treating every stripe as a waist."""
    photo, mask = subject(image)
    a = np.asarray(photo.convert("RGB"), dtype=float)
    h, w = mask.shape
    full = info["framing"] == "full"
    _, (neck, waist) = layout(image, info["framing"])
    ys = np.arange(h) / h
    xx = np.arange(w) / w
    body = (xx >= 0.21) & (xx < 0.79)
    center = (xx >= 0.43) & (xx <= 0.57)
    zone = (ys >= (max(0.14, neck - 0.02) if full else max(0.19, neck - 0.08))) & (
        ys < (0.58 if full else 1)
    )

    def match(name, limit=54):
        return mask & (np.linalg.norm(a - np.array(c[name]), axis=-1) < limit)

    def bands(name, cols=body, minimum=0.10, limit=54):
        return spans(
            zone & (match(name, limit)[:, cols].mean(1) >= minimum), max(2, round(0.013 * h))
        )

    bounds = bands("top")
    y0, y1 = round(neck * h), round(waist * h)
    if bounds:
        start, end = bounds[0][0], bounds[-1][1]
        if end - start > h * 0.15:
            y0, y1 = start, end
    y0 = max(0, y0)
    y1 = max(y0 + 1, min(h, y1))

    def row(y):
        return int(np.clip(round(12 * (y - y0) / (y1 - y0)), 0, 12))

    def field(y):
        return (ys >= y0 / h) & (ys < y / h)

    m = dict(top=y0, hem=y1, opening=2, inner_end=12, stripe=None, scarf_end=5)
    inner_bands = bands("inner", center, 0.52)
    if np.linalg.norm(np.subtract(c["inner"], c["top"])) >= 59 and inner_bands:
        upper = max(inner_bands, key=lambda pair: pair[1] - pair[0])
        m["inner_end"] = max(6, row(upper[1]))
        has_inner = match("inner")
        hit = field(min(y1, upper[1])) & (ys >= upper[0] / h)
        widths = has_inner[hit][:, body].mean(1)
        if len(widths):
            m["opening"] = 4 if np.median(widths) > 0.36 else 2
    if "stripe" in c:
        bands_found = [(i, j) for i, j in bands("stripe", body, 0.26) if y0 < i < y1 - 2]
        if bands_found:
            i, j = max(bands_found, key=lambda pair: min(pair[1], y1) - pair[0])
            start = int(np.clip(row(i), 2, 7))
            m["stripe"] = [start, min(3, max(1, round(12 * (min(j, y1) - i) / (y1 - y0))))]
    if "scarf" in c:
        hits = bands("scarf", body, 0.075, 66)
        if hits:
            m["scarf_end"] = int(np.clip(row(max(b for a, b in hits)), 4, 7))
    # Swatch for a secondary stripe, only when both the description and reference support it.
    if "blue" in info["top"].lower() and "stripe" in c:
        red, green, blue = a.transpose(2, 0, 1)
        accents = a[
            mask & field(y1)[:, None] & (blue > red + 60) & (green > red + 30) & (blue > 140)
        ]
        if len(accents) > max(12, mask.sum() * 0.003):
            m["accent"] = [int(v) for v in np.median(accents, axis=0)]
    return m, photo.crop((0, max(0, y0 - round(0.035 * h)), w, min(h, y1 + round(0.055 * h))))


def classify(info):
    top = info["top"].lower()
    for name, pattern in (
        ("vest", "vest|waistcoat"),
        ("varsity", "varsity|letterman"),
        ("hood", "hoodie|hooded sweatshirt"),
        ("knit", "sweater|jumper|pullover"),
        ("cardigan", "cardigan"),
        ("coat", "coat|trench"),
        ("jacket", "jacket|blazer"),
    ):
        if re.search(pattern, top):
            return name
    return None


def panel(tile, color, side):
    # Grouped highlights and a two-step fold, continuous over each cuboid.
    y, x = np.indices(tile.shape[:2])
    w = tile.shape[1]
    v = 1.0 - 0.09 * (x == 0) - 0.085 * (x == w - 1) + 0.065 * (x == 1)
    v += 0.06 * (y == 0) - 0.07 * (y == 1) - 0.105 * (y == len(tile) - 1)
    v += 0.06 * ((x == w - 2) & (y >= 2) & (y <= 5)) - 0.085 * ((x == 1) & (y == 6))
    v += 0.08 * ((x == w - 2) & (y == 8)) - 0.09 * ((x == w - 2) & (y == 7))
    if side in ("left", "right"):
        v *= 0.94
    tile[:, :, :3] = np.clip(np.rint(v[:, :, None] * np.asarray(color)), 0, 255).astype("uint8")
    tile[:, :, 3] = 255


def decorate(a, p, c, m, info, kind):
    top = info["top"].lower()
    color = c["top"]
    inner = c["inner"]
    trim = (246, 233, 211)
    varsity = kind == "varsity"
    knit = kind == "knit"
    vest = kind == "vest"
    hood = kind == "hood"
    chevron = knit and bool(re.search("zigzag|chevron", top))
    swatch = c.get("stripe")
    scarf = c.get("scarf")
    contrast = np.linalg.norm(np.subtract(color, inner)) > 62
    opened = visible(info.get("inner", "")) or contrast
    if knit or "button" in top and kind == "coat":
        opened = False
    gold = "yellow trim" in top or "gold trim" in top
    stripe = m["stripe"] or [4, 2]
    for view in SIDES:
        b = block(a, p, "body", view)
        o = block(a, p, "jacket", view)
        panel(b, color, view)
        o[:] = 0
        w = b.shape[1]
        if vest:
            for y in (2, 5, 8):
                fill(b, y, ALL, color, 0.79)
                fill(o, y - 1, ALL, color, 1.12)
                fill(o, y, ALL, color, 0.84)
        if knit and swatch:
            y, n = stripe
            fill(b, slice(y, y + n), ALL, swatch)
            fill(b, y + n - 1, ALL, swatch, 0.9)
        if chevron:
            for x in range(w):
                y = 2 + int(x % 4 in (1, 2))
                fill(b, y, x, trim)
                fill(b, y + 2, x, trim, 0.87)
        if kind == "jacket" and swatch:
            fill(b, 5, ALL, swatch)
        for x in range(w):
            fill(o, 10, x, color, 0.81 if x % 2 else 0.94)
            fill(o, 11, x, color, 0.67 if x % 2 else 0.74)
            if varsity:
                fill(o, 10, x, c["sleeve"], 0.92)
            if gold:
                fill(o, 11, x, (234, 172, 64), 0.9)
        if knit:
            fill(o, 0, ALL, color, 0.84)
        if scarf:
            fill(o, 0, ALL, scarf, 1.08)
            fill(o, 1, ALL, scarf, 0.81)
    b = block(a, p, "body")
    o = block(a, p, "jacket")
    if opened:
        width = m["opening"] if kind == "cardigan" else 2
        left = (8 - width) // 2
        right = 8 - left
        end = m["inner_end"] if kind in ("cardigan", "jacket") and "bottom" in c else 12
        for y in range(12):
            lo = left - (y == 0 and left > 1)
            hi = 8 - lo
            o[y, lo:hi] = 0
            inside = inner if y < end else c["bottom"]
            fill(b, y, slice(lo, hi), inside, 0.91 if y == 0 or y == end - 1 else 1)
            fill(b, y, lo, inside, 0.9 if y != end else 0.73)
            if y == end:
                fill(b, y, slice(lo, hi), inside, 0.72)
            for x in (lo - 1, hi):
                fill(o, y, x, color, 0.67 if y < 2 else 0.76)
        for x in (0, 7):
            dx = 1 if x == 0 else -1
            fill(o, 0, x, color, 0.81)
            fill(o, 1, x + dx, color, 1.19)
            if not vest:
                fill(o, 7, x, color, 0.63)
                fill(o, 8, x, color, 1.13)
        if kind == "cardigan":
            if end < 11:
                fill(b, end, 3, c["bottom"], 1.54)
            for x in (0, 6):
                fill(o, 7, slice(x, x + 2), color, 0.68)
                fill(o, slice(8, 10), slice(x, x + 2), color, 1.14)
                fill(o, 9, slice(x, x + 2), color, 0.9)
            for y in (3, 6, 9):
                fill(o, y, right, color, 0.55)
                fill(o, y, left - 1, color, 1.27)
        if vest:
            for x in (0, 7):
                fill(o, 8, x, color, 0.59)
                fill(o, 9, 1 if x == 0 else 6, color, 0.62)
            fill(o, slice(2, 5), 6, color, 0.66)
            fill(o, 2, 6, color, 1.42)
        if varsity:
            for y in (2, 4, 6, 8):
                fill(o, y, 2, trim, 0.96)
                fill(o, y, 5, color, 1.43)
            for x in (0, 7):
                fill(o, 7, x, c["sleeve"])
            for x in (1, 6):
                fill(o, 0, x, c["sleeve"])
        if gold:
            for x in (2, 5):
                fill(o, slice(3, 11), x, (235, 166, 50), 0.94)
                fill(o, 1, x, (249, 194, 80))
            for x in (1, 6):
                fill(o, 2, x, (233, 167, 67))
        if kind == "coat":
            for x in (0, 6):
                fill(o, slice(7, 10), slice(x, x + 2), inner, 1.18)
                fill(o, 7, slice(x, x + 2), inner, 0.70)
        if kind == "jacket" and swatch:
            for x in (0, 6):
                fill(o, 5, slice(x, x + 2), swatch, 1.17)
    if knit:
        for x in (2, 3, 4, 5):
            fill(o, 0, x, color, 0.7 if x in (3, 4) else 0.82)
        fill(o, 1, slice(3, 5), color, 0.88)
    if hood:
        back = block(a, p, "jacket", "back")
        for y, margin in enumerate((0, 0, 1, 1, 2, 3)):
            fill(back, y, slice(margin, 8 - margin), color, (0.71, 1.18, 1.07, 0.98, 0.84, 0.64)[y])
            if y > 1:
                for x in (margin, 7 - margin):
                    fill(back, y, x, color, 0.74)
        for x in (1, 6):
            fill(o, 0, x, color, 0.68)
            fill(o, 1, x, color, 0.62)
            fill(o, slice(2, 5), x, trim if opened else color, 1 if opened else 0.66)
            fill(o, 5, x, shade(inner, 0.56) if opened else shade(color, 0.43))
        for x in (2, 5):
            fill(o, 1, x, color, 1.2)
        for x in range(1, 7):
            if opened and x in (3, 4):
                continue
            y = 7 if x in (1, 6) else 6
            fill(o, y, x, color, 0.71)
            fill(o, slice(y + 1, 10), x, color, 1.05 if x % 3 else 0.96)
            fill(o, 9, x, color, 0.81)
    if kind == "coat" and "button" in top:
        for y in range(2, 10):
            fill(b, y, 3, color, 0.67)
            fill(b, y, 4, color, 1.23)
        for x in (0, 7):
            fill(o, 7, x, color, 1.65)
            fill(o, 8, x, color, 0.56)
        for y in (4, 6, 9):
            for x in (2, 5):
                fill(o, y, x, (241, 190, 100))
    if scarf:
        fill(o, 1, slice(2, 7), scarf, 1.05)
        fill(o, 2, slice(3, 6), scarf, 0.94)
        fill(o, 2, 6, scarf, 0.7)
        end = m["scarf_end"]
        fill(o, slice(3, end), 6, scarf)
        fill(o, end, 6, scarf, 0.78)
    for hand in ("left", "right"):
        for view in SIDES:
            sleeve = block(a, p, hand + "_arm", view)
            layer = block(a, p, hand + "_sleeve", view)
            fabric = c["sleeve"] if vest or varsity else color
            panel(sleeve[:10], fabric, view)
            layer[:10] = 0
            w = sleeve.shape[1]
            outside = w - 1 if hand == "left" else 0
            if view == "back":
                outside = w - 1 - outside
            inside = w - 1 - outside
            mid = (w - 1) // 2 if hand == "right" else w // 2
            for x in range(w):
                fill(layer, 0, x, fabric, 1.06 if x != inside else 0.88)
                if x != inside:
                    fill(layer, 1, x, fabric, 1.12 if x == mid else 1.03)
                fill(layer, 8, x, color if varsity else fabric, 0.88 if x % 2 else 0.98)
                fill(layer, 9, x, color if varsity else fabric, 0.65 if x % 2 else 0.76)
            fill(sleeve, 5, inside, fabric, 0.7)
            fill(sleeve, 6, mid, fabric, 0.76)
            fill(sleeve, 6, outside, fabric, 1.16)
            fill(sleeve, 7, outside, fabric, 0.71)
            if varsity:
                fill(layer, 7, ALL, color)
                fill(layer, 8, ALL, trim, 0.94)
            if gold:
                fill(layer, 8, ALL, (230, 162, 56))
            if kind == "coat" and "button" in top and view in ("front", hand):
                fill(layer, 8, mid, (221, 161, 66))
            if swatch and (knit or kind == "jacket"):
                y, n = stripe if knit else (5, 1)
                if "accent" in m:
                    fill(sleeve, y - 1, ALL, m["accent"])
                fill(sleeve, slice(y, y + n), ALL, swatch)
                fill(sleeve, y + n - 1, ALL, swatch, 0.91)
            if chevron:
                for x in range(w):
                    y = 2 + int(x % 4 in (1, 2))
                    fill(sleeve, y, x, trim)
                    fill(sleeve, 4 + int(x % 4 in (1, 2)), x, trim, 0.91)
                    fill(layer, 6 + int(x % 4 in (1, 2)), x, trim, 0.96)


def garment_options(skin, arm, info, colors, reference):
    """Return full garment, torso-only and sleeve-only variants. Do not alter the head."""
    if info.get("framing") not in ("full", "upper") or not visible(info.get("top", "")):
        return [], {}, None
    kind = classify(info)
    if kind is None or not {"top", "inner", "sleeve"} <= colors.keys():
        return [], {}, None
    validate_skin(skin, arm)
    c = {k: rgb(v) for k, v in colors.items()}
    m, crop = measure(reference, info, c)
    p = get_body_parts(arm)
    base = np.array(skin.convert("RGBA"))
    result = base.copy()
    decorate(result, p, c, m, info, kind)
    if "face" in c and "scarf" not in c:
        neck = block(base, p, "body")[0, 3:5]
        if (
            np.max(np.linalg.norm(neck[:, :3].astype(float) - np.array(c["face"]) * 0.78, axis=1))
            < 24
        ):
            block(result, p, "body")[0, 3:5] = neck
    if re.search("braid|long", info.get("hair", ""), re.I) and "hair" in c:
        for side in ("front", "back"):
            old = block(base, p, "jacket", side)
            # Retain the original long hair overlay including its exact alpha.
            shades = (
                np.array(c["hair"])[None, :] * np.array([0.65, 0.72, 0.82, 0.92, 1, 1.12])[:, None]
            )
            errors = np.linalg.norm(old[:, :, None, :3].astype(float) - shades, axis=-1)
            lock = (old[:, :, 3] > 0) & (errors.min(axis=-1) < 14)
            if side == "front":
                lock[:, 1:7] = False
                lock[7:] = False
            block(result, p, "jacket", side)[lock] = old[lock]
    torso, sleeves = garment_masks(arm)
    images = []
    for area in (torso | sleeves, torso, sleeves):
        item = base.copy()
        item[area] = result[area]
        image = Image.fromarray(item)
        validate_skin(image, arm)
        images.append(image)
    different = np.any(base != result, axis=2)
    return (
        images,
        dict(
            kind=kind,
            measurements=m,
            torso=int(different[torso].sum()),
            sleeves=int(different[sleeves].sum()),
        ),
        crop,
    )
