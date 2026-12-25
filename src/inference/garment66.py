"""Cross-check portable garment details against a pose-normalized source patch."""

import re
import numpy as np
from .details import rgb
from .pose66 import skeleton
from .reference import prepare, subject
from .wardrobe import to_hex


def color(p):
    return to_hex(np.uint8(np.clip(np.round(p), 0, 255)))


def dist(x, y):
    return np.linalg.norm(np.asarray(x, float) - y, axis=-1)


def bands(t):
    """Two alternating tones must cover the shirt width in at least four bands."""
    core = t[8:78, 19:81]
    rows = np.median(core, axis=1)
    shade = rows.mean(axis=1)
    dark, light = np.percentile(shade, [13, 87])
    if light - dark < 52:
        return
    high = shade > (light + dark) / 2
    inks = [np.median(rows[high == k], axis=0) for k in (False, True)]
    coherent = np.array(
        [(dist(line, inks[int(bit)]) < 60).mean() > 0.60 for line, bit in zip(core, high)]
    )
    if coherent.mean() < 0.49:
        return
    seq = np.flatnonzero(coherent)
    runs = np.split(seq, np.flatnonzero(np.diff(high[seq])) + 1)
    spans = [len(x) for x in runs if len(x) >= 2]
    if len(spans) < 5 or max(spans) > 4.5 * np.median(spans):
        return
    return dict(
        dark=color(inks[0]), light=color(inks[1]), repeat=min(5, max(3, round(len(spans) * 0.5)))
    )


def bib(t, d, words):
    """A solid chest panel and separated rails over a different neckline."""
    core = t[34:60, 29:71]
    canvas = np.median(core, axis=(0, 1))
    rail = dist(t[:34], canvas) < 58
    evidence = (
        (rail[:, 7:36].mean(1) > 0.18)
        & (rail[:, 64:93].mean(1) > 0.18)
        & (rail[:, 43:57].mean(1) < 0.45)
    )
    if (dist(core, canvas) < 53).mean() < 0.57:
        return
    named = bool(re.search(r"\b(overalls?|dungarees|apron|pinafore|bib)\b", words))
    if not named and re.search(r"coat|jacket|scarf|hoodie|blazer", words):
        return
    neck = t[:34, 40:60][evidence]
    shirt = np.median(neck, axis=(0, 1)) if len(neck) else rgb(d["outer"])
    if named and dist(rgb(d["outer"]), canvas) > 75 and dist(rgb(d["outer"]), shirt) < 80:
        shirt = rgb(d["outer"])
    if min(dist(shirt, canvas), dist(shirt, rgb(d["skin"]))) < 47:
        return
    if evidence.sum() < (4 if named else 12):
        return
    if not named and dist(canvas, rgb(d["cloth"])) > 55:
        return
    return dict(canvas=color(canvas), shirt=color(shirt))


def lettering(t, base, words):
    """Restrict recognition to one or two printed digits on sportswear."""
    if not re.search(
        r"jersey|basketball|sports|uniform|volleyball|soccer|football|athletic", words
    ):
        return
    digit = re.search(r"(?:\bnumber(?:ed)?\s*|\bno\.?\s*|#\s*|\bjersey\s+)(\d{1,2})\b", words)
    if digit is None:
        return
    region = t[16:67, 23:77]
    mask = dist(region, base) > 100
    if not 0.025 < mask.mean() < 0.41:
        return
    ink = np.median(region[mask], axis=0)
    shape = dist(region, ink) < 55
    support = shape.sum(1) >= 2
    if dist(ink, base) < 95 or not 10 <= support.sum() <= 43 or shape.mean() < 0.025:
        return
    return dict(number=digit[1], ink=color(ink))


def kit(p, q, swatch, skin, words):
    details = {}
    exposed = 0
    if min(q[13:17]) < 0.43:
        return
    for j, side in enumerate(("left", "right")):
        knee, ankle = p[13 + j], p[15 + j]
        below = swatch(0.43 * knee + 0.57 * ankle, 0.058, 0.074)
        above = swatch(0.16 * p[11 + j] + 0.84 * knee, 0.058, 0.065)
        if min(dist(below, skin), dist(above, skin)) < 68:
            exposed += 1
        knee_ink = swatch(0.93 * knee + 0.07 * ankle, 0.058, 0.065)
        if max(dist(below, skin), dist(above, skin)) < 83 and (
            min(dist(knee_ink, skin), dist(knee_ink, below)) > 91
            or (
                "knee" in words
                and knee_ink.min() > 214
                and np.ptp(knee_ink) < 18
                and dist(knee_ink, skin) > 41
            )
        ):
            details[side] = color(knee_ink)
    if exposed != 2:
        return
    if re.search(r"\bshorts\b", words):
        return dict(pads=details)
    return None


def inspect(image, d, desc):
    if desc["framing"] != "full":
        return {}
    pic, mask = subject(prepare(image))
    result = skeleton(pic)
    if result is None:
        return {}
    p, q = result
    center = p[5:7].mean(0)
    hip = p[11:13].mean(0)
    span = abs(p[5, 0] - p[6, 0])
    if min(q[5:7]) < 0.48 or min(q[11:13]) < 0.35 or span < 22 or hip[1] - center[1] < span * 0.55:
        return {}
    if abs(center[0] - hip[0]) > 0.48 * span:
        return {}
    px = np.asarray(pic.convert("RGB"), float)

    def swatch(point, dx, dy):
        x, y = point
        xs = slice(max(0, round(x - span * dx)), max(0, round(x + span * dx) + 1))
        ys = slice(max(0, round(y - span * dy)), max(0, round(y + span * dy) + 1))
        sample = px[ys, xs][mask[ys, xs].astype(bool)]
        if len(sample) < 3:
            raise IndexError
        return np.median(sample, axis=0)

    y, x = np.indices((100, 100))
    u = np.rint(center[0] + (hip[0] - center[0]) * y / 100 + (0.01 * x - 0.5) * span).astype(int)
    v = np.rint(center[1] + (hip[1] - center[1]) * y / 100).astype(int)
    if u.min() < 0 or v.min() < 0 or u.max() >= pic.width or v.max() >= pic.height:
        return {}
    if mask[v, u].astype(bool).mean() < 0.81:
        return {}
    torso = px[v, u]
    text = " ".join(desc.get(k, "") for k in ("top", "inner", "bottom", "accessory")).lower()
    marks = {}
    skin = rgb(d["skin"])
    if q[0] > 0.55 and not d.get("beard"):
        try:
            face = swatch(p[0] + [0, 0.016 * span], 0.105, 0.052)
            if (
                120 < face[0]
                and 12 < face[0] - face[2] < 120
                and face[0] > face[1] >= face[2] - 8
                and dist(face, skin) > 57
            ):
                chin = swatch(p[0] + [0, 0.065 * span], 0.08, 0.032)
                if dist(chin, face) < 41:
                    marks["skin"] = color(face)
                    skin = face
        except IndexError:
            pass
    core = torso[15:61, 20:80]
    base = np.median(core, axis=(0, 1))
    if not (d.get("tie") or d.get("bow") or d.get("sailor")):
        lines = bands(torso)
        panel = bib(torso, d, text)
        printing = lettering(torso, base, text)
        if lines:
            marks["stripes"] = lines
        elif printing:
            marks["print"] = printing
        elif panel:
            marks["bib"] = panel
        elif (
            d["top"] in ("shirt", "knit", "tee")
            and (
                (dist(core, base) < 51).mean() > 0.70
                or (dist(core, base) < 65).mean() > 0.57
                and dist(rgb(d["outer"]), rgb(d["cloth"])) < 35
            )
            and dist(base, rgb(d["outer"])) > 76
            and dist(base, skin) > 69
            and not re.search(r"coat|jacket|vest|apron|dress|overalls?", text)
        ):
            marks["shirt"] = color(base)
    if not d.get("tights") and not d.get("long_skirt"):
        try:
            shorts = kit(p, q, swatch, skin, text)
        except IndexError:
            shorts = None
        if shorts is not None:
            marks["shorts"] = shorts
    if "print" in marks or (
        "shorts" in marks and re.search(r"jersey|sports|tank top|athletic", text)
    ):
        edge = np.concatenate(
            [
                torso[:17, 10:90].reshape(-1, 3),
                torso[12:72, :7].reshape(-1, 3),
                torso[12:72, -7:].reshape(-1, 3),
            ]
        )
        sat = np.ptp(edge, axis=1)
        valid = (dist(edge, base) > 94) & (dist(edge, skin) > 74) & (sat > 53)
        if valid.sum() >= 22:
            tone = np.median(edge[valid], axis=0)
            if (dist(edge[valid], tone) < 54).mean() > 0.42:
                marks["trim"] = color(tone)
    return marks
