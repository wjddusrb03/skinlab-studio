"""Final combined option. Couple caption evidence to a connected bib and shoulder tracks."""

import re
import numpy as np
from PIL import Image
from .details import rgb
from .garment66 import color, dist
from .pose66 import skeleton
from .reference import prepare, subject
from .stitch42 import Canvas, _ramp
from .tailor66 import render, SIDES, RIM


def reinforced(image, d, desc, marks):
    text = " ".join(desc.get(k, "") for k in ("top", "inner", "bottom", "accessory")).lower()
    if (
        desc.get("framing") != "full"
        or "print" in marks
        or "stripes" in marks
        or not re.search(r"\b(?:overalls?|dungarees|bib|apron|pinafore)\b", text)
        or re.search(r"jersey|sleeveless|tank top", text)
    ):
        return marks
    pic, mask = subject(prepare(image))
    pose = skeleton(pic)
    if pose is None:
        return marks
    p, q = pose
    center = p[5:7].mean(0)
    hip = p[11:13].mean(0)
    w = abs(p[5, 0] - p[6, 0])
    length = hip[1] - center[1]
    if min(q[5:7]) < 0.43 or min(q[11:13]) < 0.32 or w < 24 or length < 0.55 * w:
        return marks
    y, x = np.indices((72, 100))
    u = np.rint(center[0] + (hip[0] - center[0]) * y / 100 + (0.01 * x - 0.5) * w).astype(int)
    v = np.rint(center[1] + length * y / 100).astype(int)
    if u.min() < 0 or v.min() < 0 or u.max() >= pic.width or v.max() >= pic.height:
        return marks
    if mask[v, u].astype(bool).mean() < 0.86:
        return marks
    pixels = np.asarray(pic.convert("RGB"), float)[v, u]
    chest = pixels[30:61, 26:74]
    cloth = np.median(chest, axis=(0, 1))
    if (dist(chest, cloth) < 57).mean() < 0.52 or dist(cloth, rgb(d["cloth"])) > 78:
        return marks
    match = dist(pixels, cloth) < 66
    a, b = match[:35, 5:38], match[:35, 62:95]
    hits = (a.mean(1) > 0.18) & (b.mean(1) > 0.18) & (match[:35, 42:58].mean(1) < 0.29)
    if hits.sum() < 4:
        return marks
    # Both straps must descend to the panel without a long break.
    start = np.flatnonzero(hits)[0]
    if start > 21:
        return marks
    for rail in (a, b):
        if (rail[start:].sum(1) > 3).mean() < 0.56:
            return marks
    shirt = np.median(pixels[:35, 38:62][hits], axis=(0, 1))
    if dist(shirt, cloth) < 78:
        return marks
    if dist(shirt, rgb(d["skin"])) < 50 and not re.search(
        r"shirt|sleeve|sweater|blouse|button|tee|polo", text
    ):
        return marks
    return dict(marks, bib=dict(canvas=color(cloth), shirt=color(shirt), cuff=bool(d.get("bare"))))


def draw(d, features, marks):
    skin = render(d, features, marks)
    bib = marks.get("bib", {})
    if not bib.get("cuff"):
        return skin
    c = Canvas(skin, d)
    c.ink.update(_ramp(bib["shirt"], "PQSTUV"))
    for side in SIDES:
        for face in RIM:
            c.put(side + "_arm", "STTS TUTT TTUS QSSQ", face, flip=side == "right")
            c.put(side + "_sleeve", ".U.. ..U. .... SSTT", face, flip=side == "right")
        c.put(side + "_arm", "STTS TUTU TUTT STTS", "top")
    return Image.fromarray(c.pixels)
