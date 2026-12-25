"""Cross-check sleeve and neckwear decisions against the reference drawing."""

import re

import numpy as np

from src.inference.auto42 import _affirmative, read_design as read42
from src.inference.auto46 import apply as previous
from src.inference.atelier47 import finish
from src.inference.details import rgb
from src.inference.reference import prepare, subject
from src.inference.regions46 import observe

WRAP = re.compile(r"\b(?:scarf|neckerchief|kerchief|cravat|ascot)\b")
TIE = re.compile(r"\b(?:necktie|tie)\b")
PROTECTED = re.compile(
    r"\b(?:rolled|folded|gauntlets?|armou?r|cloak|cape|coat|blazer|hoodie|long[ -]sleeved?)\b"
)


def _face(p, x, y, head):
    # Use a local skin reference, rejecting hairlines and shading outliers.
    # An uncertain or very small face cannot overrule the source design.
    r, g, b = p.T
    zone = (abs(x) < 0.23) & (y < 0.10 * head) & (y > -0.46 * head)
    warm = (r >= g) & (g >= b - 9) & (r - b > 11) & (r - b < 98) & (r - g < 68) & (r > 72)
    pixels = p[zone & warm]
    if len(pixels) < max(18, 0.09 * zone.sum()):
        return None
    # A hat may cover half the face. Use the unshaded cluster only if it
    # has real support, falling back to the median on low contrast faces.
    for percentile in (80, 50):
        seed = np.percentile(pixels, percentile, axis=0)
        core = pixels[np.linalg.norm(pixels - seed, axis=1) < 36]
        if len(core) >= max(12, 0.24 * len(pixels)):
            return np.median(core, axis=0)
    return None


def _measure(im, d, ev):
    crop, mask = subject(im)
    u, v = ev["origin"]
    w, h = ev["scale"]
    # Bound working memory even for high resolution drawings.
    step = max(1, int(h / 240))
    yy, xx = np.nonzero(mask[::step, ::step])
    yy, xx = yy * step, xx * step
    x, y = (xx - u) / w, (yy - v) / h
    zone = (abs(x) < 1.0) & (y < 1.28) & (y > -0.65 * v / h)
    x, y = x[zone], y[zone]
    p = np.asarray(crop.convert("RGB"))[yy[zone], xx[zone]].astype(float)
    face = _face(p, x, y, v / h)
    measured = {}
    if face is not None:
        measured["face"] = [round(float(c)) for c in face]
        measured["skin_delta"] = round(float(np.linalg.norm(face - rgb(d["skin"]))), 1)
        # Count exposed rows on each forearm. Short, isolated finger patches
        # should not have the same effect as a continuous band of bare skin.
        # Compare each pixel with the garment as well. This separates a
        # rose-colored sleeve from an equally bright peach-colored forearm.
        gap = np.linalg.norm(p - face, axis=1)
        cloth = np.linalg.norm(p - rgb(d["outer"]), axis=1)
        near = (gap < 41) & (gap + 8 < cloth) & (p[:, 0] - p[:, 2] > 10)
        for key, axis in (("left", -x), ("right", x)):
            arm = (axis > 0.27) & (axis < 0.94)
            hits = []
            for a in (0.20, 0.38, 0.56, 0.74, 0.92, 1.10):
                valid = arm & (y > a) & (y <= a + 0.18)
                hits.append(round(float(near[valid].mean()), 3) if valid.sum() >= 12 else None)
            measured[key] = hits
    if d.get("tie"):
        mark = (
            (abs(x) < 0.36)
            & (y > -0.08)
            & (y < 0.5)
            & (np.linalg.norm(p - rgb(d["tie"]), axis=1) < 48)
        )
        if mark.sum() >= 12:
            a, b = np.percentile(x[mark], (5, 95))
            measured["neck_span"] = round(float(b - a), 3)
            measured["tail"] = "left" if np.median(x[mark]) < 0 else "right"
    return measured


def _collar(d, detail, m, ev):
    if not d.get("tie") or not WRAP.search(detail) or TIE.search(detail):
        return
    neck = ev["scores"]["neck"]
    # In formal uniforms a shoulder cord can be described as a scarf.
    # In a blouse or sailor collar require visible fabric by the neck.
    formal = re.search(r"\b(?:military|suit|blazer|formal)\b", detail)
    blouse = re.search(r"\b(?:blouse|sailor)\b", detail)
    if not formal and (neck["scarf"] > neck["tie"] or (blouse and m.get("neck_span", 0) > 0.10)):
        d["scarf"] = m.get("tail", "right")
        d["accent"], d["tie"] = d["tie"], None


def _sleeves(d, old, m, ev, text):
    if (
        not m.get("face")
        or d.get("tie")
        or d.get("high_collar")
        or ev["frame"] != "full"
        or text.strip() in ("", "unknown")
    ):
        return

    def confidence(k):
        s = ev["scores"][k]
        return max(s["short"], s["bare"]) - s["long"]

    sides = [confidence(k) for k in ("left", "right")]
    body = confidence("torso")
    spans = [m[k][1:4] for k in ("left", "right")]
    if any(None in group for group in spans):
        return
    # Forearm and wrist are separate. Compare the apparent skin in the
    # older reader with the face before undoing a tentative short sleeve.
    if d["top"] == "tee":
        if (
            old["top"] != "tee"
            and max(sides) < -0.009
            and body <= 0
            and m["skin_delta"] > 48
            and max(map(max, spans)) < 0.12
        ):
            d["top"], d["sleeve"] = old["top"], old["sleeve"]
        return
    if d["top"] not in ("knit", "shirt", "field", "jacket", "puffer") or PROTECTED.search(text):
        return
    # Require connected coverage on both arms and a distinct garment color.
    if np.linalg.norm(np.subtract(m["face"], rgb(d["outer"]))) < 24:
        return
    # Allow for a long torso. Two adjacent bands before the hand must
    # contain exposed skin. A wrist alone is not sufficient.
    runs = [
        max(min(a, b) for a, b in zip(m[k][1:4], m[k][2:5]) if b is not None)
        for k in ("left", "right")
    ]
    if min(runs) > 0.20 and min(sides) > -0.01 and body > -0.01:
        d["top"], d["sleeve"] = "tee", d["outer"]


def combine(im, old, mid, a, ev):
    d = mid.copy()
    if not ev:
        return d, {}
    m = _measure(im, d, ev)
    detail = _affirmative(a.get("focus", {}).get("detail", ""))
    _collar(d, detail, m, ev)
    _sleeves(d, old, m, ev, _affirmative(a["description"]["top"]) + " " + detail)
    return d, m


def apply(im, base, a, ev):
    old, _, mid = previous(im, base, a, ev)
    d, m = combine(im, old, mid, a, ev)
    return old, mid, d, m


def read_design(reference, reviewer):
    base, audit = read42(reference, reviewer)
    image = prepare(reference)
    ev = observe(image, base, audit, reviewer)
    old, mid, d, m = apply(image, base, audit, ev)
    audit.update(reader="4.7", local46=ev, local47=m)
    audit["revisions"] = {k: [v, d[k]] for k, v in base.items() if v != d[k]}
    audit["changes47"] = {k: [v, d[k]] for k, v in old.items() if v != d[k]}
    return finish(d), audit
