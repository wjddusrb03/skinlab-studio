"""Local color measurements for a single prepared illustration. No identity lookup."""

import re

import numpy as np
from PIL import Image, ImageFilter

from src.inference.details import rgb
from src.inference.reference import subject
from src.inference.wardrobe import to_hex

COVER = re.compile(r"\b(hat|helmet|cap|hood|beanie|beret|headscarf|crown|headband)\b", re.I)


def chips(image, audit):
    box = audit["regions"].get("eyes", {}).get("box")
    if not box or min(box[2] - box[0], box[3] - box[1]) < 15:
        return None
    head = image.crop(box).convert("RGB")
    head.thumbnail((240, 196), Image.Resampling.LANCZOS)
    return head


def _anchor(pixels):
    """Find dense, central cheek pixels. Outstretched hands should have little weight."""
    h, w = pixels.shape[:2]
    r, g, b = pixels.transpose(2, 0, 1)
    y, x = np.ogrid[:h, :w]
    skin = (
        (r >= g + 4)
        & (g >= b - 8)
        & (r - b >= 14)
        & (r - b < 98)
        & (r > 124)
        & (g > 90)
        & (r - g < 62)
        & (g - b < 50)
    )
    if skin.sum() < max(10, h * w * 0.004):
        return None
    heat = np.asarray(
        Image.fromarray((skin * 255).astype("uint8")).filter(
            ImageFilter.BoxBlur(max(2, min(h, w) * 0.07))
        )
    )
    score = heat * np.exp(-6 * ((x / w - 0.50) ** 2 + (y / h - 0.55) ** 2))
    cy, cx = np.unravel_index(score.argmax(), score.shape)
    radius = min(h, w) * 0.23
    if score[cy, cx] < 50:
        return None
    region = skin & (abs(x - cx) < radius) & (abs(y - cy) < radius)
    if region.sum() < 10:
        return None
    iy, ix = np.nonzero(region)
    cx, cy = np.median(ix), np.median(iy)
    width = max(np.ptp(np.percentile(ix, [4, 96])), np.ptp(np.percentile(iy, [4, 96])))
    scale = np.clip(width * 1.32, min(w, h) * 0.19, min(w, h) * 0.63)
    return (x - cx) / scale, (y - cy) / scale, skin, [round(float(v), 2) for v in (cx, cy, scale)]


def _hues(label, p):
    """Soft agreement with a spoken color. Broad enough for shaded hair."""
    r, g, b = p.transpose(2, 0, 1)
    lo = p.min(2)
    hi = p.max(2)
    sat = hi - lo
    choices = [
        ("white|silver|platinum", (lo > 155) & (sat < 53)),
        ("gr[ae]y|ash", (sat < 38) & (hi > 70) & (hi < 235)),
        ("black|raven|ebony", (hi < 88) & (sat < 46)),
        ("blond|yellow|gold", (r > 154) & (g > b + 30) & (g > r - 54) & (r >= g - 5)),
        ("blue|navy|cyan|turquoise|aqua", (b > r + 16) & (b >= g - 10)),
        ("green|mint|olive|teal", (g > r - 9) & (g > b + 12) & (sat > 20)),
        ("purple|violet|lavender|lilac", (b > g + 12) & (r >= g - 3) & (sat > 13)),
        ("brown|chestnut|auburn", (r > g + 10) & (g >= b - 5) & (r < 211) & (r - b > 16)),
        ("pink|rose|magenta", (r > g + 18) & (b > g - 17) & (r > 125)),
        ("red|crimson|ginger|orange", (r > g + 28) & (r > b + 29) & (r > 90)),
    ]
    # "pink with blue highlights" describes pink hair even if blue matches a rule first.
    hits = [
        (m.start(), i)
        for i, (pattern, _) in enumerate(choices)
        if (m := re.search(r"\b(?:" + pattern + ")", label, re.I))
    ]
    return choices[min(hits)[1]][1] if hits else None


def hair(image, audit, d):
    head = chips(image, audit)
    if head is None:
        return {}
    p = np.asarray(head, dtype=np.int32)
    anchor = _anchor(p)
    if anchor is None:
        return {}
    x, y, skin, center = anchor
    info = audit["description"]
    cover = bool(COVER.search(info["headwear"])) or d["wear"] in {"hood", "beret"}
    upper = (abs(x) < 0.68) & (y > (-0.65 if cover else -1.16)) & (y < -0.21)
    side = (abs(x) > 0.38) & (abs(x) < 0.91) & (y > -0.60) & (y < 0.29)
    valid = (upper | side) & ~skin & (p.min(2) < 247)
    label = info["hair"]
    hue = _hues(label, p)
    if hue is not None:
        valid &= hue
    if valid.sum() < max(16, center[2] ** 2 * 0.036):
        return {}
    paint = p[valid]
    # Search a small number of common RGB cells, keeping nearby antialiased tones together.
    bins = (paint // 24) @ np.array([121, 11, 1])
    hist = np.bincount(bins)
    best = None
    for cell in np.argsort(-hist, kind="stable")[:8]:
        if hist[cell] < 3:
            break
        seed = np.median(paint[bins == cell], 0)
        hit = np.square(paint - seed).sum(1) < 32**2
        zones = [
            int(np.count_nonzero(hit & np.broadcast_to(loc, valid.shape)[valid]))
            for loc in (upper, x < -0.30, x > 0.30)
        ]
        spread = sum(n > max(3, center[2] ** 2 * 0.008) for n in zones)
        weight = int(hit.sum()) * (0.55 + 0.22 * spread)
        if best is None or weight > best[0]:
            best = weight, np.median(paint[hit], axis=0).astype(int), int(hit.sum()), zones, spread
    if best is None:
        return {}
    _, choice, count, zones, spread = best
    old = np.asarray(rgb(d["hair"]))
    delta = float(np.linalg.norm(choice - old))
    confidence = count / center[2] ** 2
    aligned = hue is not None
    take = aligned and confidence > 0.073 and spread >= 2 and delta > 39
    skin_leak = float(np.linalg.norm(old - np.asarray(rgb(d["skin"])))) < 22
    if aligned and skin_leak and spread == 3 and confidence > 0.1 and delta > 26:
        take = True
    if cover:
        take = take and min(zones[1:]) >= count * 0.10 and delta > 65
    if min(old) > 173 and max(old) < 250 and np.ptp(old) < 18 and np.ptp(choice) < 20:
        take = False
    if d["wear"] == "band":
        # A blindfold may itself be the most common color in the eye crop.
        cloth = np.asarray(rgb(d.get("band_ink") or "#17151F"))
        take = (
            take
            and aligned
            and np.linalg.norm(choice - cloth) > 68
            and min(zones[1:]) > count * 0.08
        )
    if re.search(r"\bblack\b", label, re.I) and max(old) < 62 and max(choice) > max(old):
        take = False
    if not aligned and not cover:
        take = (
            confidence > 0.23
            and spread == 3
            and delta > 125
            and min(old) > 230
            and max(choice) < 150
        )
    return dict(
        ink=to_hex(choice),
        box=audit["regions"]["eyes"]["box"],
        size=list(head.size),
        face=center,
        zones=zones,
        coverage=round(confidence, 4),
        distance=round(delta, 2),
        named=aligned,
        cover=cover,
        accept=bool(take),
    )


def tie_stroke(image, ev):
    """Look for a recurring vertical strip flanked by contrasting shirt fabric."""
    rect = ev.get("boxes", {}).get("neck")
    if not rect:
        return {}
    part = subject(image)[0].crop(rect).convert("RGB")
    if min(part.size) < 18:
        return {}
    p = np.asarray(part.resize((72, 96), Image.Resampling.BILINEAR), dtype=np.int32)
    rows = p[:62]
    candidates = []
    for ink in ("dark", "silver"):
        mid = rows.max(2)
        neutral = np.ptp(rows, axis=2) < 42
        on = neutral & ((mid < 81) if ink == "dark" else ((mid > 123) & (mid < 219)))
        flank = (rows.min(2) > 142) if ink == "dark" else (mid < 118)
        good = np.zeros_like(on)
        for offset in (7, 10, 13):
            good[:, offset:-offset] |= (
                on[:, offset:-offset] & flank[:, : -2 * offset] & flank[:, 2 * offset :]
            )
        good[:, :7] = False
        good[:, 65:] = False
        points = np.argwhere(good)
        if len(points) < 60:
            continue
        yy, xx = points.T
        support = np.unique(yy).size
        bins = len(np.unique(yy // 10))
        if support < 21 or bins < 3 or np.std(xx) > 11:
            continue
        color = np.median(rows[yy, xx], axis=0).astype(int)
        candidates.append(dict(kind=ink, coverage=int(support), ink=to_hex(color), points=len(xx)))
    return max(candidates, key=lambda c: c["coverage"], default={})
