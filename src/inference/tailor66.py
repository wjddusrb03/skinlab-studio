"""Render only the observed details, preserving the existing head, accessories and footwear."""

import numpy as np
from PIL import Image
from .blueprint import RIM
from .details import rgb
from .pilot64 import paint
from .stitch42 import Canvas, _ramp
from .finish import audit

DIGITS = (
    "111 101 101 101 111",
    "010 110 010 010 111",
    "111 001 111 100 111",
    "111 001 111 001 111",
    "101 101 111 001 001",
    "111 100 111 001 111",
    "111 100 111 101 111",
    "111 001 010 010 010",
    "111 101 111 101 111",
    "111 101 111 001 111",
)
SIDES = ("left", "right")


def stripes(c, inks):
    dark, light = inks["dark"], inks["light"]
    for face in RIM:
        parts = [("body", "jacket", 11)]
        if c.d.get("arm_length") == "long" and not c.d.get("rolled"):
            parts.extend((s + "_arm", s + "_sleeve", 9) for s in SIDES)
        for part, over, stop in parts:
            body = c.tile(part, face)
            extra = c.tile(over, face)
            for y in range(2, stop):
                tone = dark if ((y - 2) * inks["repeat"] * 2 // 9) % 2 == 0 else light
                shade = np.array(rgb(tone), float)
                for x in range(body.shape[1]):
                    factor = 0.84 if x in (0, body.shape[1] - 1) else 1.0
                    if (x + y) % 4 == 0:
                        factor += 0.059
                    if face in SIDES:
                        factor *= 0.9
                    body[y, x, :3] = np.clip(np.rint(shade * factor), 0, 255)
                extra[y] = 0
                if y in (3, 7):
                    extra[y, 0] = body[y, 0]
                    extra[y, -1] = body[y, -1]


def overalls(c, bib):
    c.ink.update(_ramp(bib["canvas"], "PQSTUV"))
    c.put(
        "body",
        ".S....S. .T....T. .S....S. .TTTTTT. .STTUTS. .TTTTTT. .STUTTS. .SSTTTS. .TTSSTS. .TTTTTT. STTTTTTS QSSSSSSQ",
    )
    c.put(
        "jacket",
        ".T----T. .U----U. .G----G. .QSUUSQ. .------. .-UUUU-. .-STTS-. .--SS--. .------. .------. -S-SS-S- QSSGGSSQ",
        clear=True,
    )
    c.put(
        "body",
        ".T....T. .S....S. ..T..T.. ..S..S.. ...TT... ...SS... ..T..T.. ..S..S.. .T....T. .S....S. TTTTTTTT SQSSSSQS",
        "back",
    )
    c.put(
        "jacket",
        ".S....S. .U....T. ..S..S.. ..T..T.. ...SU... ...TT... ..S..S.. ..U..T.. .T....T. .S....S. .S....S. QSSSSSSQ",
        "back",
        clear=True,
    )
    for side in SIDES:
        c.put("body", "STTS QSSQ", side, 10)
        c.put("jacket", "S..S QSSQ", side, 10)
    c.put("body", ".S....S. .T....T. .T....T. .S....S.", "top")


def print_kit(c, m):
    if "trim" in m:
        c.ink.update(_ramp(m["trim"], "PQSTUV"))
        c.put("body", ".STrrTS. ..TssT.. ...TT...")
        c.put("jacket", ".U----U. ..U--U.. ...UU...", clear=True)
        for side in SIDES:
            c.put("body", "dTSd dUTd dUTd dTTd dSTd dTTd dTTd dTSd dTSd", side, 2)
            c.put("jacket", ".... .S.. .T.. .... .... .... .... .... .S.. .T..", side, clear=True)
            if c.d.get("arm_length") == "short" and not c.d.get("bare"):
                for face in RIM:
                    c.put(side + "_arm", "STTT", face, 3)
                    c.put(side + "_sleeve", "QSTT", face, 3)
    if "print" not in m:
        return
    printing = m["print"]
    number = printing["number"]
    if not (number.isascii() and number.isdigit() and len(number) in (1, 2)):
        raise ValueError("Invalid chest number")
    glyphs = [DIGITS[int(n)].split() for n in number]
    if len(number) == 2 and "1" in number:
        glyphs[number.index("1")] = ["01", "11", "01", "01", "11"]
    front = c.tile("body")
    coat = c.tile("jacket")
    ink = np.array(rgb(printing["ink"]), float)
    for y, parts in enumerate(zip(*glyphs), 4):
        line = "0".join(parts)
        start = (8 - len(line)) // 2
        front[y, :, :3] = np.clip(
            np.array(rgb(c.d["outer"]))
            * np.array([0.83, 0.97, 1, 1.03, 0.98, 1, 0.94, 0.85])[:, None],
            0,
            255,
        )
        coat[y] = 0
        for x, t in enumerate(line, start):
            if t == "1":
                front[y, x, :3] = np.clip(ink * (0.91 if y == 8 else 1), 0, 255)


def shorts(c, marks):
    for side in SIDES:
        pad = marks["shorts"]["pads"].get(side)
        if pad:
            c.ink.update(_ramp(pad, "PQSTUV"))
        for face in RIM:
            limb = side + "_leg"
            outer = side + "_pants"
            c.put(limb, "fttu ufut fuff rssr sssr ssss rsss sssr", face, 1, side == "right")
            tile = c.tile(outer, face)
            tile[1:9] = 0
            c.put(outer, ".u.. fuff", face, 2, side == "right")
            if pad:
                c.put(limb, "QSST STTS QQSS", face, 5, side == "right")
                c.put(outer, "STTS .TU. QSSQ", face, 5, side == "right")
            if "trim" in marks and face == side:
                c.ink.update(_ramp(marks["trim"], "EFGHJK"))
                c.put(outer, ".H.. .H.. .G..", face, 1, flip=side == "right")


def render(design, features, marks):
    if not marks:
        return paint(design, features)
    d = dict(design)
    if "skin" in marks:
        d["skin"] = marks["skin"]
    tone = marks.get("shirt") or marks.get("bib", {}).get("shirt")
    if tone:
        d.update(outer=tone, sleeve=tone)
        if d["inner"] == design["outer"]:
            d["inner"] = tone
    try:
        c = Canvas(paint(d, features), d)
    except ValueError:
        # Older recipes can bind specific sleeve colours to their own embellishments.
        c = Canvas(paint(design, features), design)
    if "stripes" in marks:
        stripes(c, marks["stripes"])
    if "bib" in marks:
        overalls(c, marks["bib"])
    if "print" in marks or "trim" in marks:
        print_kit(c, marks)
    if "shorts" in marks:
        shorts(c, marks)
    skin = Image.fromarray(c.pixels)
    if any(audit(skin)[key] for key in ("base_gaps", "partial_outer", "unused")):
        raise ValueError("6.6 의상 UV 검사에 실패했습니다.")
    return skin
