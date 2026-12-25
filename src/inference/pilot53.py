"""Post-evaluation experiment. Never imported by the frozen 5.3 reader."""

import re
import numpy as np

from src.inference.auto49 import extend
from src.inference.auto53 import read_design as frozen
from src.inference.auto52 import changes
from src.inference.contour53 import shape
from src.inference.details import rgb
from src.inference.reference import prepare
from src.inference.tones50 import chips
from src.inference.wardrobe import hint, to_hex


def crown(im, evidence, d, hair):
    # Skin tones also include dark and saturated colors. Compare to this
    # subject's cheek, not a fixed flesh-color interval.
    if hair.get("cover") or not hair.get("face") or not hair.get("accept"):
        return {}
    if np.linalg.norm(np.subtract(rgb(d["hair"]), rgb(d["skin"]))) > 28:
        return {}
    head = chips(im, evidence)
    if head is None:
        return {}
    pixels = np.asarray(head, float)
    cx, cy, size = hair["face"]
    if size < 12:
        return {}
    yy, xx = np.indices(pixels.shape[:2])
    x, y = (xx - cx) / size, (yy - cy) / size
    band = (abs(x) < 0.44) & (yy < 0.28 * head.height) & (y < -0.52) & (pixels.min(axis=2) < 235)
    if band.sum() < max(20, 0.055 * size * size):
        return {}
    tone = np.median(pixels[band], axis=0)
    distance = np.linalg.norm(pixels - tone, axis=2)
    if np.mean(distance[band] < 45) < 0.58 or np.linalg.norm(tone - rgb(d["skin"])) < 68:
        return {}
    # Long hair continues alongside the cheeks or reaches the shoulders.
    sides = (abs(x) > 0.40) & (abs(x) < 0.93) & (y > 0.12) & (y < 0.65)
    short = sides.sum() > 0.09 * size * size and np.mean(distance[sides] < 45) < 0.1
    return dict(ink=to_hex(tone.round().astype(int)), short=bool(short))


def patterned(im, d, a, ev, local):
    if d.get("bow") or d.get("tie") or d.get("high_collar") or d.get("scarf") != "none":
        return {}
    info = a["description"]
    text = [info["top"], info["accessory"], a.get("focus", {}).get("detail", "")]
    # Parse a color across modifiers such as "red tartan ribbon". Require
    # separate textual evidence plus support from the collar crop.
    names = []
    for t in text:
        match = re.search(
            r"\b(\w+)\s+(?:plaid|striped|checked|checkered|tartan|polka[ -]dot)\s+(?:bow|ribbon)\b",
            t,
            re.I,
        )
        if not match or re.search(
            r"\b(?:no|without|hair|belt|waist)\b", t[: match.start()].split(",")[-1], re.I
        ):
            continue
        color = hint(match[1])
        if color is not None:
            names.append(color)
    if not names or not local.get("scores"):
        return {}
    repeated = sum(bool(re.search(r"\b(?:bow|ribbon)\b", t, re.I)) for t in text)
    if repeated < 2:
        return {}
    evidence = local["scores"]

    def margin(p):
        return p["bow"] - max(p["tie"], p["plain"], p["wrap"])

    if max(margin(evidence[k]) for k in ("collar", "chest")) <= 0:
        return {}
    knot = shape(im, ev, names[0])
    if not knot.get("loops") or np.linalg.norm(np.subtract(rgb(knot["ink"]), rgb(d["skin"]))) < 48:
        return {}
    return knot


def refine(im, old, a, ev, hair, local):
    d = old.copy()
    paint = crown(im, a, d, hair)
    if paint:
        d["hair"] = paint["ink"]
        if (
            paint["short"]
            and d["haircut"] in ("waves", "bob")
            and re.search(r"\b(?:curly|short|cropped|spiky)\b", a["description"]["hair"], re.I)
            and not re.search(r"\b(?:long|ponytail|braided)\b", a["description"]["hair"], re.I)
        ):
            d = extend(d)
            d.update(haircut="sweep", fringe="classic")
    loop = patterned(im, d, a, ev, local)
    if loop:
        d = extend(d)
        d["bow"] = loop["ink"]
    return d, dict(crown=paint, pattern=loop)


def read_design(reference, reviewer):
    old, a = frozen(reference, reviewer)
    new, delta = refine(
        prepare(reference), old, a, a["local46"], a["local50"].get("hair", {}), a["local52"]
    )
    return new, dict(a, reader="5.3-pilot", pilot=delta, since53=changes(old, new))
