"""Opt-in corrections after the 5.9 blind test. Read the same pixels and pose at any resolution."""

from copy import deepcopy
import re

import numpy as np
from PIL import Image

from .atelier59 import build
from .auto55 import distance
from .auto58 import hints, SIDES
from .blueprint import RIM
from .details import rgb
from .finish import audit
from .neck57 import window
from .pilot58 import unpack, dark_strap
from .reference import subject
from .stitch42 import Canvas, _ramp
from .wardrobe import to_hex


def median(p):
    return to_hex(np.median(p, axis=0).astype(int))


def pair_color(inks, limit=32):
    if len(inks) == 2 and all(inks) and distance(*inks) <= limit:
        return median([rgb(v) for v in inks])


def pale_hands(samples, lines):
    # Require both palms to be visible and achromatic. Also check that
    # the glove is not the unmasked continuation of a white background.
    if len(samples) != 2 or len(lines) != 2:
        return False
    for side, m in samples.items():
        palm = m["palm"]
        if (
            not m["reliable"]
            or not m.get("knuckles")
            or not lines[side]["hand"]
            or palm["skin"] > 0.05
            or not (0.34 < palm["light"] < 0.94)
            or not palm["ink"]
            or np.ptp(rgb(palm["ink"])) > 24
            or min(rgb(palm["ink"])) < 116
        ):
            return False
    return True


def continuous_sleeves(samples, lines, d):
    if len(samples) != 2 or len(lines) != 2:
        return False
    for side, m in samples.items():
        p = lines[side]
        if (
            not m["reliable"]
            or p["forearm"] > 0.28
            or p["fabric"] < 0.62
            or p["end_cloth"] < 0.45
            or m["palm"]["skin"] < 0.45
        ):
            return False
        for cell in m["arm"][4:9]:
            ink = cell["ink"]
            if not ink or distance(ink, d["sleeve"]) > 35 or distance(ink, d["skin"]) < 26:
                return False
    return True


def boots(pix, mask, d):
    h, w = mask.shape
    inks = []
    for half in (slice(None, w // 2), slice(w // 2, None)):
        ix = slice(int(0.969 * h), int(0.994 * h)), half
        colors = pix[ix][mask[ix]]
        if len(colors) < 12:
            return
        ink = median(colors)
        if (
            distance(ink, d["skin"]) < 47
            or np.median(np.linalg.norm(colors - rgb(ink), axis=1)) > 40
        ):
            return
        inks.append(ink)
    return pair_color(inks, 38)


def neck_color(im, pose, d):
    w = window(im, pose)
    if w is None:
        return
    art, valid = w
    p = art[42:87, 39:61]
    ok = valid[42:87, 39:61] & (np.ptp(p, axis=2) > 44)
    for key in ("skin", "outer", "hair"):
        ok &= np.linalg.norm(p - rgb(d[key]), axis=2) > 50
    if ok.mean() > 0.4:
        ink = median(p[ok])
        if (np.linalg.norm(p[ok] - rgb(ink), axis=1) < 35).mean() > 0.63:
            return ink


def braces(im, pose):
    w = window(im, pose)
    if w is None:
        return
    pix, valid = w
    inks = []
    for section in (slice(5, 40), slice(60, 95)):
        p = pix[42:, section]
        ok = (
            valid[42:, section]
            & (p[:, :, 0] > p[:, :, 2] + 32)
            & (p[:, :, 0] > p[:, :, 1] + 16)
            & (p[:, :, 0] < 185)
            & (p.mean(2) > 48)
        )
        if (ok.sum(1) > 3).mean() < 0.65:
            return
        inks.append(median(p[ok]))
    return pair_color(inks)


def missed_fold(d, samples, text, pixels, mask, pose, marks):
    if (
        len(samples) != 2
        or d["arm_length"] != "long"
        or d["rolled"]
        or d["glove"]
        or not re.search("white cuff|roll.*sleeve", text)
    ):
        return
    ink = pair_color([m["arm"][4]["ink"] for m in samples.values()])
    skins = [m["arm"][i]["ink"] for m in samples.values() for i in (6, 7)]
    if not ink or min(rgb(ink)) < 190 or not all(skins) or distance(ink, d["sleeve"]) < 34:
        return
    skin = median([rgb(v) for v in skins])
    r, g, b = rgb(skin)
    if (
        not (r > g + 18 and g > b + 7)
        or max(distance(skin, v) for v in skins) > 30
        or distance(skin, d["sleeve"]) < 60
    ):
        return
    d.update(rolled=True, skin=skin)
    marks["lining"] = ink
    if "watch" in text:
        straps = {
            s: dark_strap(pixels, mask, np.asarray(pose["joints"][s])[:3, :2], skin) for s in SIDES
        }
        if sum(bool(v) for v in straps.values()) == 1:
            side = next(s for s in straps if straps[s])
            d["handwear"][side].update(kind="band", ink=straps[side])
            d["accents"]["strap"] = side
            marks["watch"] = side


def refine(pic, old, a, pose, info):
    if not pose or a["description"]["framing"] != "full":
        return old, {}
    d = (
        deepcopy(old)
        if old.get("version") == "5.9"
        else dict(unpack(old, info), version="5.9", couture={})
    )
    original, mask = subject(pic)
    if list(original.size) != pose["size"]:
        raise ValueError("Pose dimensions differ")
    pixels = np.asarray(original.convert("RGB"), float)
    mask = np.asarray(mask, bool)
    samples = a["local55"]["measurements"]
    lines = info["profiles"]
    text = hints(a)
    hair = (a["description"]["hair"] + " " + a.get("focus", {}).get("cut", "")).lower()
    marks = {}
    finish, trim, addon = d["finishing"], d["tailoring"], d["accents"]
    hands = d["handwear"]
    missed_fold(d, samples, text, pixels, mask, pose, marks)
    if (
        d["arm_length"] == "short"
        and not d["bare"]
        and not d["glove"]
        and not (
            finish.get("cap")
            or trim.get("edging")
            or trim.get("bands")
            or trim.get("bangle")
            or d["features"].get("trim")
            or addon.get("piping")
            or d["couture"].get("school")
        )
        and not re.search("bracelet|wrist|watch|short[ -]?sleeve", text)
        and continuous_sleeves(samples, lines, d)
    ):
        for hand in hands.values():
            hand.update(kind=None, ink=None)
        for k in ("strap", "bracelet"):
            addon.pop(k, None)
        d["arm_length"] = "long"
        marks["long"] = True

    if (
        not any(h["kind"] for h in hands.values())
        and d["arm_length"] == "long"
        and pale_hands(samples, lines)
    ):
        for hand in hands.values():
            hand.update(kind="wrist", ink="#EAEAF0")
        d.update(glove="wrist", glove_ink="#EAEAF0")
        marks["gloves"] = True
    # If the tie swallowed the shirt colour, use the upper part of both sleeves.
    if d["tie"] and d["top"] == "shirt" and distance(d["tie"], d["outer"]) < 30 and d["rolled"]:
        ink = pair_color([m["arm"][3]["ink"] for m in samples.values()])
        if ink and min(distance(ink, d[k]) for k in ("skin", "tie", "hair")) > 64:
            d.update(outer=ink, sleeve=ink)
            marks["shirt"] = True
    if d["rolled"] and not (
        d["features"].get("contrast_cuffs")
        or marks.get("lining")
        or finish.get("lining")
        or trim.get("welt")
    ):
        cuff = pair_color([v.get("trim") for v in lines.values()])
        if (
            cuff
            and min(rgb(cuff)) > 145
            and distance(cuff, d["sleeve"]) > 38
            and len(samples) == 2
            and min(s["forearm"] for s in lines.values()) > 0.55
            and (
                ("white cuff" in text and min(rgb(cuff)) > 200 and np.ptp(rgb(cuff)) < 32)
                or all(
                    s["arm"][4]["ink"] and distance(s["arm"][4]["ink"], cuff) < 37
                    for s in samples.values()
                )
            )
            and (distance(cuff, d["skin"]) > 36 or "roll" in text)
        ):
            marks["lining"] = cuff
    if d["arm_length"] == "long" and d["rolled"] and "suspenders" in text and not d["tie"]:
        color = braces(pic, pose)
        if color:
            marks["braces"] = color
            if (
                d["bow"]
                and not (trim.get("edging") or finish.get("ribbon"))
                and not neck_color(pic, pose, d)
            ):
                d.update(bow=None, compact=False)
    if (
        d["glove"] == "wrist"
        and d["rolled"]
        and "shirt" in text
        and not (d["bow"] or d["tie"] or d["sailor"])
        and d["top"] in ("shirt", "tee")
    ):
        if d["top"] == "tee" and not addon.get("pouch"):
            d["top"] = "shirt"
        if "belt" in text or "pockets" in text:
            d["pockets"] = True
            marks["workshirt"] = True
    if d.get("bow") and not d["compact"] and not (finish.get("ribbon") or trim.get("edging")):
        thread = neck_color(pic, pose, d)
        if thread and distance(thread, d["bow"]) > 45:
            d["bow"] = thread
            marks["ribbon"] = True
    if (
        not trim.get("shoe")
        and (distance(d["shoe"], d["skin"]) < 42 or min(rgb(d["shoe"])) > 226)
        and (marks.get("long") or marks.get("gloves") or d["bow"])
    ):
        ink = boots(pixels, mask, d)
        if ink and distance(ink, d["shoe"]) > 63:
            d["shoe"] = ink
            marks["shoes"] = True
            if d["legs"] != "pleats" and max(rgb(ink)) < 156 and d["rolled"] and d["glove"]:
                d["footwear"] = "boots"
                d["accents"]["laces"] = True
    if marks.get("workshirt") and d["legs"] != "pleats":
        h, w = mask.shape
        roi = pixels[int(0.44 * h) : int(0.52 * h), int(0.36 * w) : int(0.64 * w)].reshape(-1, 3)
        if len(roi) > 32:
            tone = median(roi)
            if (
                distance(tone, d["skin"]) > 56
                and distance(tone, d["outer"]) > 54
                and (np.linalg.norm(roi - rgb(tone), axis=1) < 28).mean() > 0.58
            ):
                d["cloth"] = tone
    if d["wear"] == "specs" and not d["beard"]:
        if d["fringe"] == "knot" and "bun" in hair:
            marks["rim"] = True
        if d["fringe"] == "swept" and "shoulder" in hair and "wavy" in hair:
            marks["locks"] = "shoulders"
        if marks.get("workshirt") and d["fringe"] == "spikes":
            marks["locks"] = "crop"
    if (
        marks.get("workshirt")
        and d["haircut"] == "waves"
        and d["wear"] == "none"
        and "curl" in hair
    ):
        # A long cut should leave a visible trace on both shoulders.
        patch = window(pic, pose)
        if patch:
            art, valid = patch
            collar = art[38:58][valid[38:58]]
            if (
                len(collar) > 200
                and (np.linalg.norm(collar - rgb(d["hair"]), axis=1) < 39).mean() < 0.06
            ):
                marks["short_hair"] = True
    if d["wear"] == "specs" and not d["beard"] and d["fringe"] == "classic":
        if (d["haircut"] == "coils" or marks.get("watch")) and "curl" in hair:
            marks["locks"] = "crop"
        elif (
            d["haircut"] == "waves"
            and "shoulder" in hair
            and "wavy" in hair
            and not trim.get("nape")
        ):
            marks["locks"] = "shoulders"
        elif d["haircut"] == "waves" and not trim.get("nape") and not finish.get("waves"):
            marks["locks"] = "long"
    if d["updo"] == "bun" and "high bun" in hair and d["wear"] == "none":
        marks["crown"] = True
    if marks.get("watch") and trim.get("side_stripe"):
        trim.pop("side_stripe")
    if marks.get("locks") and d["tie"] and d["top"] == "shirt":
        marks["knot"] = True
    return (d, marks) if marks else (old, {})


def hair_and_specs(c, d, kind):
    # A thin bridge sits above the iris. Tint the bottom edge of the
    # lens on the face layer so it doesn't float out in front of the cheek.
    wine = d["couture"].get("spectacles") == "wine"
    c.ink.update(_ramp("#AA3246" if wine else "#483843", "PQSTUV"))
    c.ink["Z"] = tuple(
        np.rint(0.66 * np.asarray(c.ink["T"]) + 0.34 * np.asarray(c.ink["s"])).astype(int)
    )
    c.put("head", "23334323 32233422 211r1r22 2rrssrr2 rwpsspwr swissiws sZZssZZs rssssssr")
    if kind == "crop":
        c.put("hat", "43534254 35424532 42.2..31 1QP..PQ1 T..QS..T U......U", clear=True)
        c.put(
            "hat",
            "23432452 33453542 35213443 43454213 24134352 35452341 33241342 32334322",
            "top",
            clear=True,
        )
        c.put(
            "hat",
            "23453242 45321453 32342432 24321343 13421231 .21231.2 ...1..1.",
            "back",
            clear=True,
        )
    else:
        c.put(
            "hat",
            "34233453 452..343 32....23 2QP..PQ2 T..QS..T U......U 2......3 1......2",
            clear=True,
        )
        if kind == "shoulders":
            c.put(
                "hat",
                "33432334 45343443 32345332 23234343 34233243 23243322 21233232 .121.221",
                "back",
                clear=True,
            )
            c.put("jacket", "23321232 32.12.23 21.1..32 .1.....1", "back")
    for side in SIDES:
        flip = side == "right"
        if kind == "crop":
            c.put(
                "hat",
                "34224532 25343423 42325432 .3231232 TQQS..11 ----..1. ----....",
                side,
                flip=flip,
                clear=True,
            )
        else:
            c.put(
                "hat",
                "34342323 45434243 34233243 23342332 TQQS3223 2..23422 3..12342 1...2.21",
                side,
                flip=flip,
                clear=True,
            )


def paint(d, marks):
    skin = build(d)
    if not marks:
        return skin
    c = Canvas(skin, d)
    if marks.get("locks"):
        hair_and_specs(c, d, marks["locks"])
    if marks.get("crown"):
        # Keep the raised surface confined to the knot. The dark root
        # separates it from the rest of the hair in the small front view.
        c.put(
            "hat",
            "..4553.. .342124. 2.110.32 3..2..23 2.....12 1......2 2......1 1.......",
            clear=True,
        )
        c.put("head", "12221121 23433232 21r21rr2 2rrsrsr2")
        c.put(
            "hat",
            "........ ..4543.. .343254. .352343. .231212. ..1011.. ........ ........",
            "top",
            clear=True,
        )
        c.put(
            "hat",
            "..4543.. .352343. .231212. ..1011.. 12....21 23312322 .122231. ..1111..",
            "back",
            clear=True,
        )
        for side in SIDES:
            c.put(
                "hat",
                "....454. ...34243 22.12012 3..21.21 2....232 2....221 1.....1.",
                side,
                flip=side == "right",
                clear=True,
            )
    if marks.get("short_hair"):
        c.tile("jacket", "back")[:10] = 0
        c.put(
            "body",
            "ahaaddaa daahaaha aahadhaa aadahdaa dahadhaa ahadhada adaaahaa adahaaah daaadaad ahhadaha",
            "back",
        )
        c.put(
            "head",
            "32432323 24324342 32423233 24324322 13232321 21222112 11r11r11 rrssssrr",
            "back",
        )
        c.put("hat", "43235432 34512354 43235342 23241321 12123212 .1.12.1.", "back", clear=True)
    if marks.get("rim"):
        c.put("head", "2rrssrr2 rwpsspwr swissiws sHHssHHs rssssssr", y=3)
        c.put("hat", "2YY--YY2 H--YY--H H------H", y=3)
        for side in SIDES:
            c.put("hat", "YYY.....", side, 4, side == "right")
    if marks.get("knot"):
        c.ink.update(_ramp(d["tie"], "PQSTUV"))
        c.put(
            "body",
            "adassada dahTThad daaQSaaa ahdTSdha ddaTTadd ahdTSdaa dadTSadd ahdTSdah aadTSdaa addQSdda",
        )
        c.tile("jacket")[:10] = 0
        c.put(
            "jacket",
            ".ha..ah. .lhUTlh. ..dQSd.. ...TS... ...UT... ...TS... ...TS... ...TS... ...SQ... ...Q....",
        )
        c.put("jacket", ".....hhh .....dad .....dd.", y=4)
    if marks.get("ribbon"):
        c.ink.update(_ramp(d["bow"], "PQSTUV"))
        c.tile("jacket")[:10] = 0
        c.put(
            "jacket",
            ".ha..ah. .lh..hl. .UTSTTU. .TQVUQS. .SP..QS. ..S..T.. ..T..S.. ..S..Q.. ..Q.....",
        )
        if d["legs"] == "pleats":
            for face in RIM:
                c.tile("jacket", face)[10:] = 0
                c.put(
                    "body",
                    "ufuu uofu" if face in ("left", "right") else "uufutuuf ffuffuff",
                    face,
                    10,
                )
    if marks.get("braces"):
        c.ink.update(_ramp(marks["braces"], "PQSTUV"))
        c.tile("jacket")[:10] = 0
        c.put(
            "jacket",
            ".Th..hT. .Sh..hS. .S.c..S. .T....T. .S.c..S. .S....S. .Q.c..Q. .G....G. .P....P. .G....G.",
        )
        c.put(
            "jacket",
            ".T....T. .S....S. .S....S. ..Q..Q.. ..TTTS.. ...QT... ...SS... ...SQ... ...QQ...",
            "back",
        )
    if marks.get("workshirt"):
        c.tile("jacket")[:10] = 0
        c.put(
            "body",
            "ahdrrdha aadrrdaa hadadaah aaahdaaa haadadah ddaaahdd aahdaada adaahdaa haadaadh dahadaad",
        )
        c.put(
            "jacket",
            ".lh..hl. ..h..h.. ...q.... hhh..hhh dcdq.dcd .ad..da. ...q.... ...d.... ...c.... ...d....",
        )
        for face in RIM:
            part = c.tile("jacket", face)
            part[10:] = 0
            if face == "front":
                c.put("jacket", "YxxccxxY xxYjjYxx", face, 10)
            else:
                c.put(
                    "jacket",
                    ("xYYx" if part.shape[1] == 4 else "xYYxxYYx") + " " + "x" * part.shape[1],
                    face,
                    10,
                )
    if marks.get("lining"):
        c.ink.update(_ramp(marks["lining"], "PQSTUV"))
        for side in SIDES:
            for face in RIM:
                c.put(side + "_arm", "QSSQ STSQ", face, 5, side == "right")
                c.put(side + "_sleeve", "TUUT SQSS", face, 5, side == "right")
    if marks.get("gloves"):
        c.ink.update(q=(211, 214, 230), z=(249, 248, 254), c=(188, 192, 210))
        for side in SIDES:
            for face in RIM:
                c.put(side + "_arm", "qzzq zzqz qccq", face, 9, side == "right")
                c.put(side + "_sleeve", "qzzq", face, 9, side == "right")
    skin = Image.fromarray(c.pixels)
    if any(audit(skin)[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("스킨 UV 검사 실패")
    return skin
