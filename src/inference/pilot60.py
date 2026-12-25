"""Post-review experiment. Keep the sealed 6.0 reader and all its scores intact."""

from copy import deepcopy
import re

import numpy as np
from PIL import Image

from .atelier60 import build
from .auto55 import distance
from .auto58 import hints, SIDES
from .blueprint import RIM
from .details import rgb
from .finish import audit
from .neck57 import window
from .pilot58 import unpack
from .pilot59 import pair_color, median
from .reference import subject
from .stitch42 import Canvas, _ramp


def watch_side(pic, pose):
    """Require a local cluster of gold next to a bright dial on just one wrist."""
    src, mask = subject(pic)
    if list(src.size) != pose["size"]:
        raise ValueError("Incorrect wrist coordinates")
    pix = np.asarray(src.convert("RGB"), float)
    scores = {}
    for side in SIDES:
        joints = pose["joints"].get(side)
        if not joints or len(joints) < 3 or joints[2][2] < 0.55:
            return
        x, y = np.rint(joints[2][:2]).astype(int)
        radius = round(src.height * 0.026)
        if radius < 5:
            return
        patch = np.s_[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius]
        samples = pix[patch][np.asarray(mask[patch], bool)]
        if len(samples) < radius * radius:
            return
        red, green, blue = samples.T
        gold = (green > blue + 57) & (red > blue + 70) & (green > 90)
        bright = (blue > 185) & (green > 186)
        scores[side] = float(gold.mean()) if bright.mean() > 0.035 else 0
    side = max(scores, key=scores.get)
    if scores[side] > 0.045 and min(scores.values()) < 0.016:
        return side


def fabric(d, samples, words, marks):
    if len(samples) != 2 or not all(m["reliable"] for m in samples.values()):
        return
    if d["top"] != "shirt" or d["arm_length"] != "long":
        return
    inks = [pair_color([m["arm"][i]["ink"] for m in samples.values()]) for i in (1, 2, 3, 4)]
    # The central strip may be entirely tie. Require consistent fabric
    # across both shoulders and upper arms before changing the shirt.
    fabric_votes = [v for v in inks[:3] if v]
    if len(fabric_votes) >= 2 and d["tie"] and "shirt" in words:
        shirt = median([rgb(v) for v in fabric_votes])
        if (
            distance(d["tie"], d["outer"]) < 32
            and min(distance(shirt, d[k]) for k in ("skin", "hair", "tie")) > 65
            and max(distance(shirt, v) for v in fabric_votes) < 45
        ):
            d.update(outer=shirt, sleeve=shirt)
            marks["fabric"] = True
    if (
        d["rolled"]
        and inks[-1]
        and "cuff" in words
        and inks[2]
        and distance(inks[-1], d["skin"]) > 60
        and distance(inks[-1], inks[2]) > 75
        and np.ptp(rgb(inks[-1])) > 44
        and not d["features"].get("contrast_cuffs")
    ):
        marks["turnback"] = inks[-1]


def refine(pic, old, a, pose, info):
    if not pose or a["description"]["framing"] != "full":
        return old, {}
    d = (
        deepcopy(old)
        if old.get("version") in ("5.9", "6.0")
        else dict(unpack(old, info), version="5.9", couture=deepcopy(info["couture"]))
    )
    marks = {}
    words = hints(a)
    hair = a["description"]["hair"].lower()
    extra = d.get("details60", {})
    samples = a["local55"]["measurements"]
    cuffs(d, samples, info["profiles"], words, marks)
    fabric(d, samples, words, marks)
    if (
        d["rolled"]
        and not any(v["kind"] for v in d["handwear"].values())
        and re.search(r"gold(?:en)? (?:wrist)?watch", words)
    ):
        side = watch_side(pic, pose)
        if side:
            d["handwear"][side].update(kind="band", ink="#C49732")
            d["accents"]["strap"] = side
            marks["gold"] = side
    if d["wear"] == "specs" and not d["beard"]:
        if d["haircut"] == "waves" and d["fringe"] == "classic":
            if (
                extra.get("locks") == "long"
                and rgb(d["hair"])[0] > rgb(d["hair"])[2] + 40
                and d["bow"]
            ):
                marks["chestnut"] = True
            if d["rolled"] and "curl" in hair and d["finishing"].get("waves"):
                patch = window(pic, pose)
                if patch:
                    art, valid = patch
                    match = valid & (np.linalg.norm(art - rgb(d["hair"]), axis=2) < 47)
                    # Suppress shirt shadows. Dark creases are common but a curl
                    # occupies an appreciable fraction of the shoulder width.
                    if max(match[:22, :36].sum(), match[:22, 64:].sum()) < 0.30 * 22 * 36:
                        marks["crop"] = True
        if d["updo"] == "bun" and ("bun" in hair or extra.get("crown")):
            marks["high"] = True
    if (
        d["haircut"] == "bob"
        and d["fringe"] == "classic"
        and "short" in hair
        and (extra.get("workshirt") and not d["beard"] and d["wear"] == "none")
    ):
        marks["tousled"] = True
    if (
        d["bow"]
        and d["legs"] == "pleats"
        and not d["compact"]
        and (marks.get("chestnut") or marks.get("high"))
    ):
        marks["tails"] = True
    if marks.get("crop") and d["tie"] and d["top"] == "shirt":
        marks["tie"] = True
    if d["rolled"] and "suspenders" in words and not (d["bow"] or d["tie"]):
        if "brown suspenders" in words:
            marks["braces"] = True
    return (d, marks) if marks else (old, {})


def cuffs(d, samples, profiles, words, marks):
    if (
        len(samples) != 2
        or len(profiles) != 2
        or d["top"] != "shirt"
        or d["glove"]
        or d["rolled"]
        or not all(s["reliable"] for s in samples.values())
        or any(h["kind"] for h in d["handwear"].values())
    ):
        return
    if d["bare"] and d["bow"] and distance(d["bow"], d["outer"]) < 48:
        light = pair_color([s["arm"][1]["ink"] for s in samples.values()])
        if (
            light
            and min(rgb(light)) > 190
            and distance(light, d["skin"]) > 22
            and "white" in words
            and not re.search("sleeveless|strapless", words)
            and not d["accents"].get("piping")
            and not d["finishing"].get("binding")
        ):
            d.update(outer=light, sleeve=light, bare=False)
            marks["fabric"] = True
    if (
        d["arm_length"] != "long"
        or "roll" not in words
        or min(p["forearm"] for p in profiles.values()) < 0.7
    ):
        return
    # JPEG subsampling can muddy one of the folded white cuffs.
    edge = pair_color([s["arm"][4]["ink"] for s in samples.values()], 66)
    if not edge or min(rgb(edge)) < 178 or distance(edge, d["sleeve"]) < 70:
        return
    contrast = {}
    for side, s in samples.items():
        bare = s["arm"][7]["ink"]
        end = s["arm"][9]["ink"]
        if not bare or not end or distance(bare, d["skin"]) > 40:
            return
        contrast[side] = np.mean(rgb(bare)) - np.mean(rgb(end))
    d["rolled"] = True
    marks["turnback"] = edge
    if "watch" in words and max(contrast.values()) > 42 and min(contrast.values()) < 12:
        side = max(contrast, key=contrast.get)
        d["handwear"][side].update(kind="band", ink="#353341")
        d["accents"]["strap"] = side
        marks["watch"] = side


def cropped(c, specs):
    # Short curls finish above the collar. Preserve the neck and the shirt.
    c.put("head", "23323223 32443342 22321233 32133212 21232122 21121211 1rr11rr1 rrssssrr", "back")
    c.put(
        "hat", "33453432 45233454 23452343 34324322 23234312 1212.211 .1..1...", "back", clear=True
    )
    c.put(
        "hat",
        "23234323 34423443 23543452 43432343 32343233 23435424 34324323 23432342",
        "top",
        clear=True,
    )
    c.tile("jacket", "back")[:9] = 0
    c.put(
        "body",
        "ddaaaadd ahdahhaa aaahaada aahaaaha ahadadah aadahaaa daahhada adahaaha daaadhaa",
        "back",
    )
    for side in SIDES:
        c.put(
            "head",
            "23234223 34322332 12343433 12123222 1rr12232 rssr1221 rssr1rr1 rrssssrr",
            side,
            flip=side == "right",
        )
        c.put(
            "hat",
            "34223432 45343543 32324324 2.121432 ...21121 .....1..",
            side,
            flip=side == "right",
            clear=True,
        )
        if specs:
            c.put("hat", "YYHH....", side, 4, side == "right")
    if specs:
        c.put("head", "23334323 32233422 211r1r22 2rrssrr2 rwpsspwr swissiws sHHssHHs rssssssr")
        c.put("hat", "34233452 452..343 32....23 2YY..YY2 H..YY..H X......X", clear=True)
    else:
        c.put("head", "23334323 32233422 211r1r22 2rrssrr2 rwpsspwr swissiws sbrssrbs rssssssr")
        c.put("hat", "43534234 3432.453 22.1..32 1..2..21 1......2", clear=True)
    # Remove old hanging front strands, retaining the central shirt placket.
    for col in (0, 1, 6, 7):
        part = c.tile("jacket")
        part[:6, col] = 0
        body = c.tile("body")
        body[:6, col] = (*c.ink["a"], 255)


def pleats(c, d):
    c.ink.update(_ramp(d["bow"], "PQSTUV"))
    # Lift the ribbon off the waistband and separate its two falling tails.
    c.put(
        "body",
        "adassada aharrdha aadhaaaa daaaahad aaahdaha dahdahda adahadaa ahdahaaa dhadahad aadaahda",
        "front",
    )
    c.tile("jacket")[:10] = 0
    c.put(
        "jacket", ".lh..hl. ..dUTd.. .UTSTTU. .TQVUQS. ..S..T.. ..T..S.. ..U..S.. ..T..Q.. ..S....."
    )
    for face in RIM:
        side = face in ("left", "right")
        c.tile("jacket", face)[10:] = 0
        c.put("body", "uffu foff" if side else "futututf ooffoffo", face, 10)
        for leg in SIDES:
            part = leg + "_leg"
            c.put(part, "ufut tfut tfvt ufvt tfvu uftu tfut rssr", face, flip=leg == "right")
            c.tile(leg + "_pants", face)[:8] = 0
            c.put(
                leg + "_pants", "..t. ..t. ..v. ..t. ..t. ..v. fuff ....", face, flip=leg == "right"
            )


def paint(d, marks):
    skin = build(d)
    if not marks:
        return skin
    c = Canvas(skin, d)
    if marks.get("tails"):
        pleats(c, d)
    if marks.get("chestnut"):
        # A generic warm hair ramp doubles the red shift in already saturated browns.
        # Blend each shade back toward the sampled material without changing the bow.
        clean = _ramp(d["hair"], "012345")
        for part in ("head", "hat", "jacket"):
            for face in (*RIM, "top", "bottom"):
                tile = c.tile(part, face)
                original = tile.copy()
                for k in "012345":
                    use = (original == (*c.ink[k], 255)).all(axis=2)
                    tile[use, :3] = np.clip(np.asarray(clean[k]) + (10, 6, 3), 0, 255)
        c.ink.update(clean)
        c.put("jacket", "32....43 2......3 3......2 2......3 12....21 2......2")
    if marks.get("crop") or marks.get("tousled"):
        cropped(c, bool(marks.get("crop")))
        if marks.get("tousled"):
            c.put("jacket", "hhh..hhh dGd..dGd .ad..da.", y=3)
            if d["accents"].get("belt"):
                c.ink.update(_ramp(d["accents"]["belt"], "PQSTUV"))
                for face in RIM:
                    band = {"left": "SQST", "right": "TSQS", "back": "STQSTQSS"}.get(
                        face, "STQccQTS"
                    )
                    c.put("jacket", band, face, y=10)
        if marks.get("tie"):
            c.ink.update(_ramp(d["tie"], "PQSTUV"))
            c.put("hat", "34335423 453..432 21.2..23")
            if d.get("details60", {}).get("dial"):
                c.put("jacket", ".....hhh .....dad .....dd.", y=4)
            c.put(
                "jacket",
                ".lh..hl. ..hUTh.. ...QS... ...TS... ...TU... ...TS... ...TS... ...TS... ...QS... ....Q...",
            )
    if marks.get("high"):
        # Bound the knot with a dark root; side locks continue onto the jacket.
        c.put(
            "hat",
            "..4554.. .431124. 32.21.23 2YY..YY2 H..YY..H H......H 2......3 1......2",
            clear=True,
        )
        c.put(
            "hat",
            "..4553.. .453245. .342134. ..1011.. 12.23.21 23312322 .122231. ..1111..",
            "back",
            clear=True,
        )
        c.put(
            "hat",
            "........ ..4554.. .435343. .342354. .231212. ..1011.. ........ ........",
            "top",
            clear=True,
        )
        c.put("jacket", "2......2 1......2 .......1")
    if marks.get("turnback"):
        c.ink.update(_ramp(marks["turnback"], "PQSTUV"))
        for side in SIDES:
            for face in RIM:
                c.put(side + "_arm", "STTS QSSQ", face, 5, side == "right")
                c.put(side + "_sleeve", "TUUT STSQ", face, 5, side == "right")
    if marks.get("braces"):
        c.ink.update(_ramp("#714430", "PQSTUV"))
        c.put(
            "jacket",
            ".Th..hT. .Sh..hS. .S.c..S. .T....T. .S.c..S. .S....S. .Q.c..Q. .G....G. .P....P. .G....G.",
        )
        c.put(
            "jacket",
            ".T....T. .S....S. .S....S. .Q....Q. ..T..S.. ..Q..T.. ..S..S.. ...SQ... ...QQ..."
            if d["fringe"] == "braid"
            else ".T....T. .S....S. .S....S. ..Q..Q.. ..TTTS.. ...QT... ...SS... ...SQ... ...QQ...",
            "back",
        )
    side = marks.get("gold") or marks.get("watch")
    if side:
        c.ink.update(_ramp(d["handwear"][side]["ink"], "PQSTUV"))
        for face in RIM:
            c.put(side + "_arm", "rssr QSTQ rssr", face, 8)
            c.put(side + "_sleeve", "---- QSTQ ----", face, 8)
        c.put(side + "_sleeve", ".Uw. TzQT", side, 8)
    skin = Image.fromarray(c.pixels)
    stats = audit(skin)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("스킨 UV 검사 실패")
    return skin
