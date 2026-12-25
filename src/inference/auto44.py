"""Cross-check head, outer panels and sleeves without relying on names or series."""

import re

import numpy as np

from src.inference.auto42 import _affirmative, _yes
from src.inference.auto42 import read_design as read42
from src.inference.auto43 import _primary, reconcile
from src.inference.details import rgb
from src.inference.reference import layout, prepare, subject
from src.inference.wardrobe import sample, to_hex

LAYER = re.compile(r"\b(?:vest|cardigan|cape|cloak|jacket|coat|blazer|open|uniform|overcoat)\b")
TIE = re.compile(r"\b(?:neck[ -]?)?tie\b")
HEAD = re.compile(r"\b(?:hat|bonnet|cap|helmet|crown|headband|bow|ribbon|headdress|headpiece)\b")
HUES = re.compile(r"\b(?:blue|purple|green|pink|red|orange|teal|yellow)\b")


def _dist(p, q):
    return np.linalg.norm(np.subtract(p, q, dtype=float), axis=-1)


def _region(pixels, mask, start, end):
    """Normalized horizontal ranks among foreground pixels in each occupied scanline."""
    h = mask.shape[0]
    a, b = max(0, int(h * start)), min(h, int(h * end))
    band = mask[a:b]
    y, x = np.nonzero(band)
    u = (band.cumsum(1)[y, x] - 0.5) / band.sum(1)[y]
    return pixels[a:b][y, x], u, (y + 0.5) / max(1, b - a)


def _hair(d, info, focus, pixels, mask, head):
    if d["wear"] in {"hood", "beret"} or d["beard"]:
        return
    text = info["hair"].lower()
    detail = _affirmative(focus.get("cut", ""))
    covered = HEAD.search(info["headwear"].lower()) or HEAD.search(detail)
    anchor = _primary(text)
    if not anchor:
        return
    if re.search(r"\b(?:light|pastel|pale)\b", detail) and HUES.search(text):
        anchor = _primary("light " + text)
    old = rgb(d["hair"])
    saturated = HUES.search(text) and np.ptp(old) < 28
    if not covered and not saturated:
        return
    # Allow for hats or an arm above the crown displacing the estimated hairline.
    p, u, t = _region(pixels, mask, 0, head * 1.55)
    region = (t > 0.20) if covered else (t < 0.92)
    region &= (t < 0.62) | (abs(u - 0.5) > 0.14)
    region &= _dist(p, rgb(d["skin"])) > 34
    # Project chroma toward the described hue, retaining shadow and highlight variations.
    axis = np.array(anchor) - np.mean(anchor)
    if np.ptp(anchor) < 25:
        matches = np.ptp(p, axis=1) < 30
    else:
        matches = (p - p.mean(axis=1, keepdims=True)) @ (axis / np.linalg.norm(axis)) > 22
    strands = p[region & matches]
    if len(strands) < max(25, 0.12 * region.sum()):
        return
    pick = sample(strands, old, anchor)
    near = _dist(strands, pick) < 31

    def hue_error(color):
        # A shaded lock can differ in brightness while retaining the described pigment.
        delta = np.subtract(color, anchor, dtype=float)
        return np.linalg.norm(delta - 0.6 * delta.mean())

    if near.mean() >= 0.10 and hue_error(pick) + 24 < hue_error(old) and _dist(pick, anchor) < 111:
        d["hair"] = to_hex(pick)


def _panels(d, base, info, detail, p, u):
    """Protect color panels on either side of a brighter placket or exposed undershirt."""
    top = info["top"].lower()
    if not LAYER.search(top + " " + detail) or len(p) < 36:
        return
    outer, center = rgb(base["outer"]), rgb(d["outer"])
    # If the previous estimate survived, allow a correction only with two matching cues.
    cue = _primary(detail)
    if _dist(outer, center) < 50:
        if cue is None or _primary(top) != cue or _dist(cue, outer) < 90:
            return
        side = (abs(u - 0.5) > 0.13) & (abs(u - 0.5) < 0.39)
        outer = sample(p[side], outer, cue)
        if _dist(cue, outer) + 40 >= _dist(cue, center):
            return

    def support(col):
        close = _dist(p, col) < 44
        halves = []
        for flank in ((u > 0.04) & (u < 0.33), (u > 0.67) & (u < 0.96)):
            if not flank.any():
                return 0.0
            halves.append(close[flank].mean())
        return min(halves)

    score, other = support(outer), support(center)
    if score < 0.14 or _dist(outer, rgb(d["skin"])) < 30:
        return
    endorsed = cue is not None and _dist(cue, outer) + 28 < _dist(cue, center)
    middle = abs(u - 0.5) < 0.12
    under = middle.any() and (_dist(p[middle], center) < 44).mean() > other + 0.18
    if (endorsed and (under or score >= other * 0.55)) or (under and score > other + 0.09):
        d["outer"] = to_hex(outer)
        if d["top"] not in {"puffer", "varsity"}:
            d["sleeve"] = d["outer"]


def _tie(d, info, focus, detail, p, u, t):
    if not d.get("tie"):
        return
    body = " ".join(_affirmative(info[k]) for k in ("top", "accessory", "inner"))
    direct = bool(TIE.search(body))
    named = bool(TIE.search(detail))
    ribbon = re.search(r"\b(?:bow[ -]?tie|ribbon|cravat|neckerchief)\b", body + " " + detail)
    competing = re.search(r"\b(?:scarf|bow|lace|straps?|cords?|brooch|zipper)\b", detail)
    # A small vertical strip under a collar can disambiguate a scarf or wide bow.
    neck = (t < 0.48) & (abs(u - 0.5) < 0.14)
    stripe = neck & (_dist(p, rgb(d["tie"])) < 56)
    narrow = 0.035 * neck.sum() < stripe.sum() < 0.28 * neck.sum() and np.ptp(t[stripe]) > 0.15
    if (
        ribbon
        or not (direct or named)
        or (not named and not _yes(focus.get("tie", "")))
        or (not named and competing and not narrow)
    ):
        d["tie"] = None


def _sleeves(d, info, focus, detail, p, u, t):
    if d.get("tie") or len(p) < 50 or info["framing"] != "full":
        return
    text = info["top"].lower() + " " + detail
    if d["top"] == "tee" and re.search(r"\b(?:rolled[ -]up|rolled|pushed up) sleeves?\b", text):
        d["top"] = "shirt"
        return
    if d["top"] not in {"field", "puffer", "knit", "shirt", "jacket", "tee"}:
        return
    if re.search(r"\b(?:long[ -]sleeve\w*|coat|blazer|cloak|cape|hoodie)\b", text):
        return
    if not re.match(r"^a\b", focus.get("arms", "").strip(), re.I):
        return
    skin = rgb(d["skin"])
    if _dist(skin, rgb(d["outer"])) < 55 or max(skin) - min(skin) < 16:
        return
    bare = _dist(p, skin) < 44
    fractions = []
    for side in (u < 0.17, u > 0.83):
        elbow = side & (t > 0.42) & (t < 0.91)
        if elbow.sum() < 12:
            return
        fractions.append(bare[elbow].mean())
    if min(fractions) > 0.28 and not d.get("high_collar"):
        d["top"] = "tee"
        d["sleeve"] = d["outer"]
    elif (
        d["top"] == "tee"
        and max(fractions) < 0.04
        and re.search(r"\b(?:armor|armour|gauntlets?|long gloves)\b", text)
    ):
        d["top"] = "field"


def revise(image, base, audit, *, previous=None):
    """Compare against the exact 4.3 design, sharing all local model observations."""
    prev = previous if previous is not None else reconcile(image, base, audit)
    d = prev.copy()
    info = audit["description"]
    if audit.get("segmentation") == "uncertain" or info["framing"] == "portrait":
        return d
    focus = audit.get("focus", {})
    detail = _affirmative(focus.get("detail", ""))
    crop, mask = subject(image)
    pixels = np.asarray(crop.convert("RGB"), dtype=float)
    head, waist = layout(image, info["framing"])[1]
    _hair(d, info, focus, pixels, mask, head)
    p, u, t = _region(pixels, mask, head + 0.1 * (waist - head), waist)
    _panels(d, base, info, detail, p, u)
    _tie(d, info, focus, detail, p, u, t)
    _sleeves(d, info, focus, detail, p, u, t)
    return d


def read_design(reference, reviewer):
    base, audit = read42(reference, reviewer)
    image = prepare(reference)
    old = reconcile(image, base, audit)
    new = revise(image, base, audit, previous=old)
    audit["reader"] = "4.4"
    audit["revisions"] = {k: [v, new[k]] for k, v in base.items() if new[k] != v}
    audit["changes44"] = {k: [v, new[k]] for k, v in old.items() if new[k] != v}
    return new, audit
