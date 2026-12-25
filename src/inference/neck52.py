"""Find a neck ribbon using caption location, CLIP crops and a local pigment footprint."""

import re
import numpy as np
from src.inference.reference import subject
from src.inference.auto42 import _affirmative
from src.inference.wardrobe import hint, to_hex
from src.inference.details import rgb
from src.inference.auto49 import extend

ORNAMENT = re.compile(r"\b(?:(\w+)[ -])?(bow[ -]?tie|ribbon[ -]tie|ribbon|bow)\b")
ELSEWHERE = re.compile(
    r"\b(hair|head|waist|belt|hips?|wrist|sleeve|back|boots?|shoes?|hat|shoulder|braid|headband|sash|ponytail)\b"
)


def captions(audit):
    desc = audit["description"]
    for field, text in (
        ("top", desc["top"]),
        ("detail", audit.get("focus", {}).get("detail", "")),
        ("accessory", desc["accessory"]),
    ):
        for segment in re.split(r"[,.;]|\band\b", text.lower()):
            clause = _affirmative(segment)
            if ELSEWHERE.search(clause):
                continue
            for match in ORNAMENT.finditer(clause):
                color = hint(match[1] or "")
                certain = "tie" in match[2] or re.search(
                    r"\b(neck|chest|collar|neckline)\b", clause
                )
                yield field, color, bool(certain)


def pigment(im, ev, d, anchor):
    if not ev.get("origin"):
        return {}
    u, v = ev["origin"]
    w, h = ev["scale"]
    crop, mask = subject(im)
    yy, xx = np.nonzero(mask)
    x, y = (xx - u) / w, (yy - v) / h
    area = (abs(x) < 0.3) & (y > -0.075) & (y < 0.52)
    x, y = x[area], y[area]
    p = np.asarray(crop.convert("RGB"))[yy[area], xx[area]].astype(float)
    if len(p) < 20:
        return {}
    # A local patch must be distinct from both flesh and the dominant garment.
    gap = np.linalg.norm(p - rgb(d["skin"]), axis=1)
    outer = np.linalg.norm(p - rgb(d["outer"]), axis=1)
    valid = (gap > 48) & (outer > 40)
    if anchor is not None:
        dist = np.linalg.norm(p - anchor, axis=1)
        valid &= (dist < 90) & (dist < outer + 10)
    else:
        valid &= (np.ptp(p, axis=1) > 80) & (outer > 75)
    seed = valid & (abs(x) < 0.16) & (y < 0.30)
    if seed.sum() < max(6, 0.001 * w * h):
        return {}
    seedink = np.median(p[seed], axis=0)
    mark = valid & (np.linalg.norm(p - seedink, axis=1) < 60)
    if mark.sum() < max(6, 0.0015 * w * h):
        return {}
    # A tie forms a narrow tail. A bow typically spans both sides and flares
    # horizontally close to the collar, above any decorative tails.
    head = mark & (y < 0.32)
    if head.sum() < 6:
        return {}
    left, right = np.percentile(x[head], [5, 95])
    center = np.median(x[head])
    zones = [((y >= i) & (y < i + 0.09) & mark) for i in (-0.04, 0.03, 0.10, 0.17, 0.24)]
    bands = [np.percentile(x[z], [5, 95]) for z in zones if z.sum() >= 5]
    width = max((b - a for a, b in bands), default=0.0)
    tail = (mark & (y > 0.34)).sum() / head.sum()
    return dict(
        ink=to_hex(np.median(p[head], axis=0).astype(int)),
        width=round(float(width), 3),
        balance=round(float(min(-left, right)), 3),
        offset=round(float(abs(center)), 3),
        tail=round(float(tail), 3),
        share=round(float(head.sum() / (w * h)), 4),
    )


def apply(im, prior, audit, ev, local):
    if prior.get("bow") or not local.get("scores"):
        return prior.copy(), {"action": "keep"}
    hits = list(captions(audit))
    anchor = next(
        (ink for _, ink, _ in sorted(hits, key=lambda h: not h[2]) if ink is not None), None
    )
    scores = local["scores"]

    def margin(k):
        q = scores[k]
        return q["bow"] - max(q["tie"], q["plain"], q["wrap"])

    near, wide = margin("collar"), margin("chest")
    high = max(near, wide)
    certain = any(explicit for _, _, explicit in hits)
    info = dict(hints=len(hits), explicit=certain, action="keep")
    if not hits and (
        high < 0.006 or re.search("choker|necklace", audit.get("focus", {}).get("detail", ""), re.I)
    ):
        return prior.copy(), info
    ink = pigment(im, ev, prior, anchor)
    info.update(ink)
    shape = bool(
        ink
        and ink["width"] >= 0.14
        and ink["balance"] >= 0.035
        and ink["offset"] < 0.075
        and ink["tail"] < 0.6
        and ink["share"] < 0.10
    )
    info["wide"] = shape
    # Keep ordinary ties unless a wide mark and independent evidence agree.
    if prior.get("high_collar") or prior["scarf"] != "none":
        return prior.copy(), info
    if prior.get("tie") and not (shape and certain and high > 0.002):
        return prior.copy(), info
    accept = (shape and ((hits and high > -0.018) or (near > 0.007 and wide > 0.005))) or (
        anchor is not None and high > 0.004 and (certain or len(hits) >= 2) and bool(ink)
    )
    if not accept or ink["balance"] < 0.018 or ink["width"] > 0.50:
        return prior.copy(), info
    if "scarf" in audit.get("focus", {}).get("detail", "").lower() and high <= 0.005:
        return prior.copy(), info
    d = extend(prior)
    d.update(bow=ink["ink"], tie=None)
    info.update(action="bow")
    return d, info
