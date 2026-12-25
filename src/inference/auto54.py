"""Fuse independent wrist, shoulder, neckline and head observations."""

import re
import numpy as np
from src.inference.auto49 import extend
from src.inference.auto52 import changes
from src.inference.auto53 import read_design as previous
from src.inference.atelier53 import base
from src.inference.details import rgb
from src.inference.limbs54 import observe
from src.inference.pilot53 import refine
from src.inference.reference import prepare, subject


def bands(image, ev, d):
    """Measure exposed skin and neutral cloth along both arms, relative to the torso."""
    if not ev.get("origin") or min(ev.get("scale", [0])) < 24:
        return {}
    crop, mask = subject(image)
    x0, y0 = ev["origin"]
    w, h = ev["scale"]
    yy, xx = np.nonzero(mask)
    x, y = (xx - x0) / w, (yy - y0) / h
    select = (abs(x) > 0.23) & (abs(x) < 1.05) & (y > -0.04) & (y < 1.55)
    x, y = x[select], y[select]
    p = np.asarray(crop.convert("RGB"))[yy[select], xx[select]].astype(float)
    diff = p - rgb(d["skin"])
    shift = diff.mean(axis=1).clip(-48, 22)
    dist = np.linalg.norm(diff - 0.8 * shift[:, None], axis=1)
    skin = (dist < 38) & (p[:, 0] > p[:, 2] + 14) & (p[:, 0] >= p[:, 1]) & (p[:, 1] > p[:, 2] - 10)
    dark = p.max(axis=1) < 90
    white = (p.min(axis=1) > 196) & (np.ptp(p, axis=1) < 19)
    result = {}
    for side, u in (("left", -x), ("right", x)):

        def ratio(flag, a, b):
            keep = (u > 0) & (y >= a) & (y < b)
            if keep.sum() < max(10, 0.003 * w * h):
                return 0.0
            return round(float(flag[keep].mean()), 4)

        result[side] = dict(
            upper=min(ratio(skin, 0, 0.20), ratio(skin, 0.20, 0.38)),
            forearm=ratio(skin, 0.55, 0.98),
            wrist=ratio(skin, 0.98, 1.32),
            hand=ratio(skin, 1.1, 1.55),
            dark=ratio(dark, 0.84, 1.50),
            white=ratio(white, 0.84, 1.50),
        )
    return result


def gap(scores, view, cue, others):
    row = scores.get(view)
    if not row:
        return -1.0
    return row[cue] - max(row[c] for c in others.split())


def finish(d):
    return dict(
        rolled=d.get("rolled", d.get("cuff") == "rolled"),
        glove=d.get("glove", "long" if d.get("cuff") == "gloves" else None),
        glove_ink=d.get("glove_ink"),
        bare=d.get("bare", False),
        arm_length=d["arm_length"],
    )


def sleeves(d, a, signals, scores, local):
    parts = finish(d)
    if not signals or not scores or a["description"]["framing"] != "full":
        return parts

    def peak(key):
        return max(s[key] for s in signals.values())

    def vote(k, t, against):
        return gap(scores, k, t, against)

    top = a["description"]["top"].lower()
    cues = local.get("scores", {}).get("outfit", {})
    arm = vote("arms", "tank", "shirt cap")
    shoulder = vote("shoulders", "tank", "shirt cap")
    exposed = peak("upper")
    detached = cues.get("gloves", 0) - cues.get("long", 0) > 0.008
    named = re.search(r"sleeveless|halter|bikini|tank top|off.shoulder|strapless", top)
    # Detached sleeve captions also fire on robes and armour. Require a
    # visible shoulder opening or separate evidence for covered hands.
    detail = a.get("focus", {}).get("detail", "").lower()
    blocked = (
        re.search(r"jacket|coat|blazer|armou?r|robe|rolled", top + " " + detail)
        or "long sleeve" in detail
    )
    hand_support = max(vote("hands", shade, "skin hidden") for shade in ("white", "dark")) > 0.006
    aperture = exposed > 0.16 and arm > 0.007 or named or detached and hand_support
    if not blocked and aperture and shoulder > 0.012 and arm > -0.008 and not parts["rolled"]:
        parts.update(bare=True, arm_length="short")
    # A single crop with no fingers may match a dark jacket. Require support
    # from the other wrist or the wider view and matching local fabric.
    if not parts["glove"]:
        candidates = []
        for ink in ("dark", "white"):
            both, left, right = [vote(k, ink, "skin hidden") for k in ("hands", "left", "right")]
            if not (
                both > 0.006
                and max(left, right) > -0.006
                or min(left, right) > 0.004
                or min(left, right) > -0.008
                and max(left, right) > 0.005
                and both > -0.022
            ):
                continue
            if peak(ink) < 0.065 or (peak("hand") > 0.36 and max(left, right) < 0.014):
                continue
            if ink == "white" and max(left, right) < 0.01 and peak("white") < 0.15:
                continue
            candidates.append((both + max(left, right), ink))
        if candidates:
            ink = max(candidates)[1]
            high = parts["bare"] and detached and min(s[ink] for s in signals.values()) > 0.19
            parts.update(
                glove="long" if high else "wrist",
                glove_ink="#292734" if ink == "dark" else "#E6E7EF",
            )
    fold = vote("arms", "fold", "shirt cap tank")
    if not parts["bare"] and parts["glove"] != "long":
        if (
            fold > 0.017
            and "shirt" in top
            and cues.get("rolled", 0) > cues.get("long", 0)
            and (peak("wrist") > 0.19 or parts["glove"] or peak("forearm") > 0.35)
        ):
            parts.update(rolled=True, arm_length="long")
        elif (
            parts["rolled"]
            and fold < 0.007
            and peak("wrist") < 0.05
            and peak("hand") < 0.08
            and not parts["glove"]
        ):
            parts.update(rolled=False)
    return parts


def hairstyle(a, scores, hair):
    if hair.get("cover"):
        return None
    style = a["description"]["hair"].lower()
    text = style + " " + a.get("focus", {}).get("cut", "").lower()
    if re.search(r"twin|pigtails|two buns|double bun|braids?", style):
        return None
    for kind, pattern in [("bun", r"\bbun\b|top.?knot"), ("pony", "pony.?tail")]:
        gain = gap(scores, "head", kind, "short loose " + ("pony" if kind == "bun" else "bun"))
        if (
            (gain > 0 and re.search(pattern, style))
            or (gain > 0.009 and re.search(pattern, text))
            or (gain > 0.029 and "short" not in style)
        ):
            return kind
    return None


def combine(im, old, a, ev, hair, local, targeted):
    d, meta = refine(im, old, a, ev, hair, local)
    source = extend(d)
    scores = targeted.get("scores", {})
    signals = bands(im, ev, source) if scores else {}
    ends = sleeves(source, a, signals, scores, local)
    updo = hairstyle(a, scores, hair)
    compact = source.get("compact", False)
    sailor = None
    if not compact and (source.get("bow") or source.get("tie")):
        if gap(scores, "neck", "sailor", "ribbon tie plain") > 0.010:
            sailor = source.get("bow") or source["tie"]
    meta.update(ends=ends, compact=compact, updo=updo, sailor=sailor, bands=signals)
    if not updo and not sailor and ends == finish(source):
        return d, meta
    new = dict(base(source), version="5.4", updo=updo, sailor=sailor, compact=compact, **ends)
    if sailor:
        new.update(bow=None, tie=None)
    if updo:
        new.update(haircut="bun", fringe="knot")
    return new, meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    im = prepare(reference)
    views = observe(im, a["local46"], reviewer)
    d, info = combine(im, old, a, a["local46"], a["local50"].get("hair", {}), a["local52"], views)
    diff = changes(old, d)
    return d, dict(a, reader="5.4", local54=info, focus54=views, changes54=diff, since53=diff)
