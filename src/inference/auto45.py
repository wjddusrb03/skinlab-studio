"""Recover clothing evidence obscured by jackets, legwear and one-sided poses."""

import re

import numpy as np

from src.inference.auto42 import _affirmative, _ankle_length, _yes
from src.inference.auto42 import read_design as read42
from src.inference.auto43 import BARE, DRESS, PANTS, SKIRT
from src.inference.auto44 import _dist, _region, revise as revise44
from src.inference.details import rgb
from src.inference.reference import layout, prepare, subject
from src.inference.wardrobe import hint, to_hex

LEGWEAR = re.compile(r"\b(?:tights|stockings?|pantyhose|leggings?)\b")
FORMAL = re.compile(r"\b(?:suit|blazer|uniform)\b")
CONFLICT = re.compile(
    r"\b(?:bows?|ribbon|scarf|brooch|ascot|cravat|straps?|lace|chains?|pendant|tassel|zipper)\b"
)
LONG = re.compile(
    r"\b(?:long[ -]sleeve\w*|rolled|pushed[ -]up|overcoat|cloak|cape|blazer|hoodie)\b"
)


def _lower(d, audit, mask):
    """Distinguish a layer worn over stockings from two legs and from a dress shirt."""
    info = audit["description"]
    focus = audit.get("focus", {})
    upper, lower = (_affirmative(info[k]) for k in ("top", "bottom"))
    detail, hem = (_affirmative(focus.get(k, "")) for k in ("detail", "lower"))
    local = audit.get("regions", {}).get("lower", {})
    part = local.get("detail", {}).get("garment")
    if d["legs"] == "pleats":
        if PANTS.search(lower) and PANTS.search(hem) and part in {"pants", "shorts"}:
            if not (DRESS.search(upper + " " + detail) or SKIRT.search(lower + " " + hem)):
                d.update(legs="jeans", tights=None)
                if "long_skirt" in d:
                    d["long_skirt"] = False
        return
    dress = bool(DRESS.search(upper + " " + detail))
    hosiery = bool(LEGWEAR.search(lower + " " + hem))
    edge = local.get("cues", {}).get("hem") or {}
    # Knee socks can sit under trousers. Require corroboration in the lower crop
    # before overruling legwear named in the full view.
    scores = local.get("similarities", {})
    split = max(scores.get(k, 0.0) for k in ("pants", "shorts"))
    skirt = max(scores.get(k, 0.0) for k in ("skirt", "dress"))
    conflict = PANTS.search(lower) and (
        re.search(r"\bshorts\b", lower) or not scores or split > skirt + 0.01
    )
    layered = hosiery and part == "skirt" and edge.get("drop", 0) > 0.20 and not conflict
    if not layered and (not dress or PANTS.search(lower) or PANTS.search(hem)):
        return
    d["legs"] = "pleats"
    if dress:
        d["cloth"] = d["outer"]
    elif edge.get("rgb"):
        d["cloth"] = to_hex(edge["rgb"])
    if hosiery:
        tone = hint(lower if LEGWEAR.search(lower) else hem)
        if tone:
            d["tights"] = to_hex(tone)
    if "long_skirt" in d:
        d["long_skirt"] = bool(_ankle_length(mask) and not layered)


def _restore_tie(d, base, focus, text, pixels, u, t):
    """Look for a vertical strip below the collar when a formal shirt was detected."""
    if d.get("tie") or not base.get("tie") or d["scarf"] != "none" or d.get("high_collar"):
        return
    if not _yes(focus.get("tie", "")) or not FORMAL.search(text) or CONFLICT.search(text):
        return
    if not re.search(r"\b(?:white|light|cream|pale)(?: \w+)? shirt\b", text) or d["top"] not in {
        "shirt",
        "jacket",
    }:
        return
    neck = (t < 0.48) & (abs(u - 0.5) < 0.20)
    if neck.sum() < 60:
        return
    p = pixels[neck]
    light = (p.min(1) > 155) & (np.ptp(p, axis=1) < 48)
    dark = (p.mean(1) < 125) & (_dist(p, rgb(d["outer"])) > 46)
    if light.mean() < 0.07 or not 0.025 < dark.mean() < 0.40:
        return
    if np.unique((t[neck][dark] * 16).astype(int)).size >= 4:
        d["tie"] = to_hex(np.median(p[dark], axis=0).round().astype(int))


def _arms(d, focus, text, pixels, u, t):
    if (
        d.get("tie")
        or d.get("high_collar")
        or d["top"] not in {"jacket", "field", "shirt", "puffer", "knit", "tee"}
    ):
        return
    if not re.match(r"^a\b", focus.get("arms", "").strip(), re.I):
        return
    skin = rgb(d["skin"])
    near = (_dist(pixels, skin) < 45) & (pixels[:, 0] - pixels[:, 2] > 17)
    bare = []
    for flank in (u < 0.25, u > 0.75):
        elbow = flank & (t > 0.34) & (t < 0.95)
        if elbow.sum() < 24:
            return
        bare.append(near[elbow].mean())
    if d["top"] == "tee":
        if max(bare) < 0.04 and not BARE.search(text):
            if re.search(r"\b(?:cloak|cape)\b", text):
                d["top"] = "coat"
            elif "vest" in text and "sleeves" in text:
                d["top"] = "shirt"
        return
    if LONG.search(text) or _dist(skin, rgb(d["outer"])) < 55:
        return
    if max(bare) > 0.42 or (max(bare) > 0.28 and min(bare) > 0.075):
        d.update(top="tee", sleeve=d["outer"])


def refine(image, base, audit, previous):
    """Apply only clothing corrections. Keep the same colors for hair and upper garment."""
    d = previous.copy()
    info = audit["description"]
    if info["framing"] == "portrait" or audit.get("segmentation") == "uncertain":
        return d
    crop, mask = subject(image)
    _lower(d, audit, mask)
    focus = audit.get("focus", {})
    if info["framing"] != "full" or not focus:
        return d
    head, waist = layout(image, "full")[1]
    pixels, u, t = _region(np.asarray(crop.convert("RGB"), dtype=float), mask, head, waist)
    text = " ".join(_affirmative(info[k]) for k in ("top", "inner", "accessory"))
    text += " " + _affirmative(focus.get("detail", ""))
    _restore_tie(d, base, focus, text, pixels, u, t)
    _arms(d, focus, text, pixels, u, t)
    return d


def revise(image, base, audit):
    return refine(image, base, audit, revise44(image, base, audit))


def read_design(reference, reviewer):
    base, audit = read42(reference, reviewer)
    image = prepare(reference)
    previous = revise44(image, base, audit)
    design = refine(image, base, audit, previous)
    audit["reader"] = "4.5"
    audit["revisions"] = {k: [v, design[k]] for k, v in base.items() if design[k] != v}
    audit["changes45"] = {k: [v, design[k]] for k, v in previous.items() if design[k] != v}
    return design, audit
