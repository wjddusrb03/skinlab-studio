"""Reconcile garment descriptions with measured torso pixels. Keep the 4.1/4.2 schema."""

import re

import numpy as np

from src.inference.auto42 import _affirmative, _ankle_length
from src.inference.auto42 import read_design as read42
from src.inference.details import rgb
from src.inference.reference import layout, prepare, subject
from src.inference.wardrobe import hint, sample, to_hex

DRESS = re.compile(
    r"\b(?:gown|sundress|pinafore|dress(?![ -](?:shirt|shoes?|pants|trousers|code|jacket)))\b"
)
SKIRT = re.compile(r"\b(?:mini|maxi|pleated[- ])?skirt\b")
PANTS = re.compile(r"\b(?:trousers|pants|shorts|jeans|slacks)\b")
BARE = re.compile(r"\b(?:sleeveless|tank[ -]top|short[ -]sleeve[ds]?|strapless)\b")


def _primary(text):
    # Discard an accent, lining or trim color and require a leading garment color.
    main = re.split(r"\b(?:with|over|under|trim|accent|lining|collar|buttons?)\b", text)[0]
    if re.search(r"\b(?:and|striped|plaid|checkered)\b", main):
        return None
    anchor = hint(main)
    if anchor is None:
        return None
    if re.search(r"\b(?:deep|dark)\b", main):
        return tuple(int(c * 0.64) for c in anchor)
    if re.search(r"\b(?:light|pale|pastel)\b", main):
        return tuple(int(c * 0.50 + 127) for c in anchor)
    return anchor


def _outer(crop, mask, bounds, anchor, old):
    """Use row-local torso centers so outstretched limbs do not shift the sampling strip."""
    if anchor is None or np.linalg.norm(np.subtract(old, anchor)) < 80:
        return old
    head, waist = bounds
    height = mask.shape[0]
    y0 = int((head + 0.15 * (waist - head)) * height)
    y1 = int((head + 0.91 * (waist - head)) * height)
    band = mask[y0:y1]
    if not band.any():
        return old
    ys, xs = np.nonzero(band)
    size = band.sum(axis=1)
    mid = np.cumsum(band, axis=1)[ys, xs] / size[ys]
    center = (mid >= 0.19) & (mid <= 0.81)
    pix = np.asarray(crop.convert("RGB"))[y0:y1][ys[center], xs[center]].astype(float)
    if len(pix) < 30:
        return old
    candidate = sample(pix, old, anchor)
    if np.linalg.norm(np.subtract(candidate, anchor)) + 42 >= np.linalg.norm(
        np.subtract(old, anchor)
    ):
        return old
    close = np.linalg.norm(pix - candidate, axis=1) <= 35
    # Reject small isolated emblems, not just low total pixel counts.
    if close.mean() < 0.095 or len(np.unique(ys[center][close])) < 0.36 * len(band):
        return old
    return candidate


def reconcile(image, design, audit):
    """Apply the same changes to a live read or saved measurements, with no sample IDs."""
    d = design.copy()
    info = audit["description"]
    if audit.get("segmentation") == "uncertain" or info["framing"] == "portrait":
        return d
    focus = audit.get("focus", {})
    upper = _affirmative(info["top"])
    lower = _affirmative(info["bottom"])
    detail = _affirmative(focus.get("lower", ""))
    crop, mask = subject(image)
    measured = _outer(
        crop, mask, layout(image, info["framing"])[1], _primary(upper), rgb(d["outer"])
    )
    d["outer"] = to_hex(measured)
    if d["top"] not in {"puffer", "varsity"}:
        d["sleeve"] = d["outer"]
    if info["framing"] != "full":
        return d
    dress = bool(DRESS.search(upper))
    if d["legs"] != "pleats" and (dress or SKIRT.search(upper + " " + detail)):
        if not PANTS.search(lower) or SKIRT.search(detail) or DRESS.search(detail):
            d["legs"] = "pleats"
            if dress:
                d["cloth"] = d["outer"]
            if re.search(r"\b(?:tights|stockings|pantyhose)\b", lower):
                tone = hint(lower)
                if tone:
                    d["tights"] = to_hex(tone)
            if "long_skirt" in d:
                d["long_skirt"] = bool(
                    re.search(
                        r"\b(?:ankle|maxi|floor|full[ -]length|long (?:dress|skirt))\b",
                        upper + " " + detail,
                    )
                    and _ankle_length(mask)
                )
    if (
        BARE.search(upper)
        and not re.search(r"long[ -]sleeve|coat|jacket|blazer|cardigan|cloak", upper)
        and not d.get("tie")
        and d["top"] in {"shirt", "knit", "field"}
    ):
        d["top"] = "tee"
        if "high_collar" in d:
            d["high_collar"] = False
    return d


def read_design(reference, reviewer):
    base, audit = read42(reference, reviewer)
    revised = reconcile(prepare(reference), base, audit)
    audit["reader"] = "4.3"
    audit["revisions"] = {k: [v, revised[k]] for k, v in base.items() if v != revised[k]}
    return revised, audit
