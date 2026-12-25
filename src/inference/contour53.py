"""Measure a collar detail even when the collar and ribbon share a pigment."""

import re
import numpy as np
from src.inference.wardrobe import to_hex
from src.inference.neck52 import captions


def shape(im, ev, color):
    if not ev.get("origin") or color is None:
        return {}
    cx, cy = ev["origin"]
    w, h = ev["scale"]
    box = (round(cx - 0.34 * w), round(cy - 0.08 * h), round(cx + 0.34 * w), round(cy + 0.46 * h))
    if min(box[2] - box[0], box[3] - box[1]) < 14:
        return {}
    arr = np.asarray(im.convert("RGBA").crop(box).resize((80, 64)), dtype=float)
    p = arr[:, :, :3]
    a = np.asarray(color, dtype=float)
    # Relative chroma keeps saturated knots in both bright and shadowed checks.
    brightness = p.mean(axis=2)
    neutral = np.ptp(a) < 45
    if neutral:
        valid = (np.ptp(p, axis=2) < 42) & (abs(brightness - a.mean()) < 73)
    else:
        vec = p - brightness[:, :, None]
        target = a - a.mean()
        sim = (vec @ target) / (np.linalg.norm(target) * np.maximum(1, np.linalg.norm(vec, axis=2)))
        valid = (sim > 0.73) & (np.ptp(p, axis=2) > 38) & (abs(brightness - a.mean()) < 96)
    valid &= arr[:, :, 3] > 128
    # Accumulate inner creases as well as the external contour.
    dx = np.abs(np.diff(brightness, axis=1, prepend=brightness[:, :1]))
    dy = np.abs(np.diff(brightness, axis=0, prepend=brightness[:1]))
    ridge = (np.maximum(dx, dy) > 17) & valid
    # Allow an off-center knot in a three-quarter pose.
    best = None
    for y in range(5, 40, 3):
        for x in range(24, 57, 4):
            parts = [
                (slice(y, y + 12), slice(x + lo, x + hi))
                for lo, hi in ((-15, -4), (-4, 4), (4, 15))
            ]
            left, m, right = [int(valid[q].sum()) for q in parts]
            e, f, g = [int(ridge[q].sum()) for q in parts]
            wings = min(left, right)
            support = min(e, g)
            quality = (
                2 * min(wings, 55)
                + min(m, 45)
                + 3 * min(support, 15)
                + min(f, 15)
                - 0.7 * abs(x - 40)
                - 0.4 * abs(y - 18)
            )
            if best is None or quality > best[0]:
                best = quality, x, y, wings, m, support, f
    _, x, y, wings, center, edges, knot = best
    zone = np.s_[y : y + 12, x - 15 : x + 15]
    area = valid[zone]
    if not area.any():
        return {}
    ink = np.median(p[zone][area], axis=0)
    if neutral and a.mean() > 175:
        ink = 0.45 * ink + 0.55 * a
    return dict(
        x=x,
        y=y,
        wings=wings,
        center=center,
        edges=edges,
        knot=knot,
        ink=to_hex(ink.astype(int)),
        neutral=bool(neutral),
        loops=bool(wings >= 19 and center >= 12 and edges >= 4 and knot >= 3),
    )


def neckline(im, d, evidence, ev, local):
    hits = list(captions(evidence))
    focus = evidence.get("focus", {}).get("detail", "")
    desc = evidence["description"]
    text = ", ".join([desc["top"], desc["accessory"], focus]).lower()
    formal = bool(
        re.search(r"\b(blazer|tuxedo|suit|formal|dinner jacket|vest|waistcoat|butler)\b", text)
        and re.search(r"\bbow[ -]?tie\b", text)
        and not re.search(r"\b(sailor|school|ribbon|plaid|uniform|skirt)\b", text)
    )
    if d.get("bow"):
        return d, formal, {"action": "retain"}
    if (
        not hits
        or not local.get("scores")
        or d.get("tie")
        or d.get("high_collar")
        or d.get("scarf") != "none"
    ):
        return d, False, {"action": "skip"}
    anchor = next((ink for _, ink, _ in hits if ink is not None), None)
    detail = shape(im, ev, anchor)
    # A lifted arm can displace the torso estimate. For checked fabrics,
    # seek the darker thread below the first collar window as well.
    if (
        not detail.get("loops")
        and ev.get("origin")
        and anchor is not None
        and re.search(r"\b(plaid|checked|checkered|tartan)\b", text)
    ):
        x, y = ev["origin"]
        w, h = ev["scale"]
        thread = np.array(anchor) * 0.55 + np.mean(anchor) * 0.35
        for shift in (0, -0.25, 0.25):
            patch = shape(im, dict(ev, origin=[x + w * shift, y + 0.40 * h]), thread)
            if patch.get("loops"):
                detail = dict(patch, offset=[shift, 0.40])
                break

    def margin(key):
        s = local["scores"][key]
        return s["bow"] - max(s["plain"], s["tie"], s["wrap"])

    high = max(margin("collar"), margin("chest"))
    detail.update(action="keep", hints=len(hits), margin=round(high, 5))
    if (
        len({field for field, _, _ in hits}) >= 2
        and detail.get("loops")
        and high > -0.012
        and not re.search(r"\b(scarf|neckerchief|cravat|choker)\b", text)
    ):
        detail["action"] = "restore"
        return dict(d, bow=detail["ink"]), formal, detail
    return d, False, detail
