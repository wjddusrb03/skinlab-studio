"""Use local CLIP garment views and foreground measurements to check the 4.5 draft."""

import re

import numpy as np

from src.inference.auto42 import _affirmative, _yes
from src.inference.auto42 import read_design as read42
from src.inference.auto43 import BARE
from src.inference.auto44 import _dist, revise as revise44
from src.inference.auto45 import CONFLICT, LONG, refine as refine45
from src.inference.details import rgb
from src.inference.reference import prepare, subject
from src.inference.regions46 import COLORS, observe
from src.inference.wardrobe import hint, sample, to_hex

TAILORED = re.compile(r"\b(?:suit|blazer|uniform|vest|waistcoat)\b")
OVER = re.compile(r"\b(?:coat|blazer|jacket|cardigan|vest|striped|suit|cape|uniform)\b")


def _dominant(scores):
    return max(COLORS, key=scores.get)


def _layers(d, text, scores, pixels, u, v):
    # Ask the two side panels, the whole torso and caption to agree. Only change
    # the swatch when both sides contain actual pixels of the proposed color.
    if not OVER.search(text) or d["top"] in {"varsity", "puffer"}:
        return
    name = _dominant(scores["panels"])
    if name != _dominant(scores["torso"]) or hint(text) != hint(name):
        return
    target = hint(name)
    old = rgb(d["outer"])
    if target is None or _dist(old, target) < 98:
        return
    body = (v > 0.12) & (v < 0.86)
    sides = body & (abs(u) > 0.16) & (abs(u) < 0.48)
    if sides.sum() < 80:
        return
    candidate = sample(pixels[sides], old, target)
    if _dist(candidate, target) + 48 >= _dist(old, target):
        return
    near = _dist(pixels, candidate) < 39
    for flank in (u < 0, u > 0):
        section = sides & flank
        if section.sum() < 32 or near[section].mean() < 0.17:
            return
    center = body & (abs(u) < 0.15)
    # Never swap a distinct lining into the sleeves.
    if center.any() and near[center].mean() > near[sides].mean() + 0.19:
        return
    if (
        center.any()
        and (_dist(pixels[center], old) < 40).mean() > 0.26
        and _dominant(scores["inner"]) != name
    ):
        d["inner"] = d["outer"]
    d["outer"] = d["sleeve"] = to_hex(candidate)


def _tie_color(d, pixels, u, v):
    # A slanted tie can move horizontally. Keep a swatch only when the same
    # pigment recurs in at least three separate bands beneath the collar.
    chest = (abs(u) < 0.15) & (v > 0) & (v < 0.54)
    ink = pixels.mean(1) < 148
    for k in ("outer", "skin"):
        ink &= _dist(pixels, rgb(d[k])) > 39
    strip = ink & chest
    if strip.sum() < 14 or strip.sum() > 0.6 * chest.sum():
        return None
    sample_color = sample(pixels[strip], None)
    if sample_color is None:
        return None
    ink &= _dist(pixels, sample_color) < 35
    if len(np.unique((v[ink & chest] * 10).astype(int))) >= 3:
        return to_hex(sample_color)
    return None


def _tie(d, text, focus, scores, pixels, u, v):
    if "tie" not in d or d["tie"] or d.get("high_collar") or d["scarf"] != "none":
        return
    if not _yes(focus.get("tie", "")) or CONFLICT.search(text) or not TAILORED.search(text):
        return
    if d["top"] not in {"jacket", "shirt", "knit", "field"}:
        return
    neck = scores["neck"]
    if neck["tie"] < max(neck["bow"], neck["scarf"]) + 0.008 or neck["tie"] + 0.009 < neck["plain"]:
        return
    if scores["torso"]["tie"] < scores["torso"]["bow"]:
        return
    col = _tie_color(d, pixels, u, v)
    # A contrasting shirt exposed by a narrow lapel can look like a tie.
    lining = re.search(r"\b(\w+) (?:inner |under)?shirt\b", text)
    if col and lining and (anchor := hint(lining[1])) is not None:
        delta = np.subtract(rgb(col), anchor, dtype=float)
        if abs(delta.mean()) < 110 and np.linalg.norm(delta - 0.75 * delta.mean()) < 64:
            return
    if col:
        d["tie"] = col
        if d["top"] in {"knit", "field"}:
            d["top"] = "shirt"


def _arms(d, text, evidence, arm_reply):
    if (
        d.get("tie")
        or d.get("high_collar")
        or d["top"] not in {"jacket", "tee", "shirt", "field", "puffer", "knit"}
    ):
        return

    def margin(key):
        score = evidence["scores"][key]
        return max(score["short"], score["bare"]) - score["long"]

    torso = margin("torso")
    sides = []
    for side in ("left", "right"):
        exposed = [x or 0.0 for x in evidence[side]]
        # Fingers alone may overlap a coat. Look for an exposed forearm above
        # the wrist, with independent support from the same side's image.
        sides.append((margin(side), max(exposed[1:3])))
    if d["top"] == "tee":
        if BARE.search(text) and not re.search(r"\b(?:robe|overcoat|cloak)\b", text):
            return
        if all(bare < 0.10 for _, bare in sides) and (
            (max(s for s, _ in sides) < -0.012 and torso < -0.01)
            or ("robe" in text and min(s for s, _ in sides) < -0.01)
        ):
            d["top"] = "coat" if "robe" in text else "shirt"
        return
    if LONG.search(text) or re.search(r"\b(?:rolled|folded|gauntlets?|armou?r)\b", text):
        return
    if torso > 0.013 and (
        any(score > 0.015 and bare > 0.22 for score, bare in sides)
        or all(score > 0.005 and bare > 0.16 for score, bare in sides)
        or (not arm_reply and torso > 0.033 and min(score for score, _ in sides) > 0)
    ):
        d["top"] = "tee"
        d["sleeve"] = d["outer"]


def combine(image, interim, audit, evidence):
    d = interim.copy()
    if not evidence:
        return d
    scores = evidence["scores"]
    info = audit["description"]
    focus = audit.get("focus", {})
    top = _affirmative(info["top"])
    text = " ".join(
        (
            top,
            *(_affirmative(info[k]) for k in ("inner", "accessory")),
            _affirmative(focus.get("detail", "")),
        )
    )
    crop, mask = subject(image)
    cx, cy = evidence["origin"]
    width, length = evidence["scale"]
    ys, xs = np.nonzero(mask)
    u, v = (xs - cx) / width, (ys - cy) / length
    band = (abs(u) < 0.56) & (v > -0.1) & (v < 1)
    p = np.asarray(crop.convert("RGB"), float)[ys[band], xs[band]]
    _layers(d, top, scores, p, u[band], v[band])
    _tie(d, text, focus, scores, p, u[band], v[band])
    if top.strip() not in {"", "unknown"} or focus.get("detail"):
        _arms(d, text, evidence, focus.get("arms", ""))
    return d


def apply(image, base, audit, evidence):
    old = revise44(image, base, audit)
    mid = refine45(image, base, audit, old)
    return old, mid, combine(image, mid, audit, evidence)


def read_design(reference, reviewer):
    base, audit = read42(reference, reviewer)
    image = prepare(reference)
    evidence = observe(image, base, audit, reviewer)
    old, mid, d = apply(image, base, audit, evidence)
    audit["reader"] = "4.6"
    audit["local46"] = evidence
    audit["revisions"] = {k: [v, d[k]] for k, v in base.items() if d[k] != v}
    audit["changes46"] = {k: [v, d[k]] for k, v in old.items() if d[k] != v}
    return d, audit
