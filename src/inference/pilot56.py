"""Optional post-review study of wrist overlap, light cuffs and thin trim."""

from copy import deepcopy
import re
import numpy as np
from PIL import Image
from src.inference.atelier56 import base, build
from src.inference.auto42 import _affirmative
from src.inference.auto55 import distance
from src.inference.blueprint import RIM
from src.inference.details import rgb
from src.inference.finish import audit
from src.inference.reference import subject
from src.inference.stitch42 import Canvas, _ramp
from src.inference.wardrobe import to_hex


def white_at_wrist(pixels, mask, arm):
    # With crossed forearms the palm can be assigned to the opposite elbow.
    # Check the neighbourhood of both endpoints even if the hand skeleton is off.
    elbow, wrist = arm[1:3, :2]
    radius = np.linalg.norm(wrist - elbow) * 0.31
    if radius < 4:
        return None
    y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
    area = ((x - wrist[0]) ** 2 + (y - wrist[1]) ** 2 <= radius**2) & mask
    cells = pixels[area]
    if len(cells) < 0.65 * np.pi * radius**2:
        return None
    gloved = (cells.min(1) > 185) & (np.ptp(cells, axis=1) < 21)
    if gloved.mean() > 0.05 and gloved.sum() >= 12:
        return to_hex(np.median(cells[gloved], 0).astype(int))
    return None


def inner_fold(measurements, sleeve):
    # Sample lining instead of requiring a strictly neutral white cuff.
    inks = []
    for m in measurements.values():
        cells = m["arm"]
        if not m["reliable"] or len(cells) < 8:
            return None
        ink = cells[4].get("ink")
        if (
            not ink
            or min(rgb(ink)) < 162
            or distance(sleeve, ink) < 46
            or cells[4]["skin"] > 0.45
            or cells[6]["skin"] < 0.55
        ):
            return None
        inks.append(ink)
    if len(inks) == 2 and distance(*inks) < 24:
        return inks[0]


def white_neck(pixels, mask, center, width):
    # A pale bow needs both wings plus the much narrower vertical tails.
    y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
    dx, dy = (x - center[0]) / width, (y - center[1]) / width
    neutral = mask & (pixels.min(2) > 178) & (np.ptp(pixels, axis=2) < 21)
    loops = neutral & (dy > -0.10) & (dy < 0.07) & (abs(dx) < 0.18)
    tails = neutral & (dy > 0.08) & (dy < 0.32) & (abs(dx) < 0.15)
    wanted = max(6, width**2 * 0.002)
    if min((loops & (dx < -0.035)).sum(), (loops & (dx > 0.035)).sum(), tails.sum()) >= wanted:
        return to_hex(np.median(pixels[loops | tails], axis=0).astype(int))


def refine(pic, old, a, pose, info):
    profiles = info.get("profiles", {})
    if len(profiles) != 2 or not pose or a["description"]["framing"] != "full":
        return old, {}
    d = deepcopy(old)
    marks = {}
    caption = a["description"]
    words = " ".join(
        _affirmative(s)
        for s in (caption["top"], caption["accessory"], a.get("focus", {}).get("detail", ""))
    )
    left, right = [np.asarray(pose["joints"][s], float)[:, :2] for s in ("left", "right")]
    center = (left[0] + right[0]) / 2
    width = abs(left[0, 0] - right[0, 0])
    if width < 15:
        return old, {}
    art, mask = subject(pic)
    pixels = np.asarray(art.convert("RGB"), float)
    ends = info["ends"].copy()
    hands = deepcopy(info["handwear"])
    accents = d.get("accents", {}).copy()
    crossed = (left[0, 0] - right[0, 0]) * (left[2, 0] - right[2, 0]) < 0
    if (
        crossed
        and "white gloves" in words
        and ends["arm_length"] == "short"
        and min(p["forearm"] for p in profiles.values()) > 0.60
        and not any(v["kind"] == "band" for v in hands.values())
    ):
        inks = [white_at_wrist(pixels, mask, arm) for arm in (left, right)]
        if all(inks) and distance(*inks) < 25:
            hands = {s: dict(kind="wrist", ink=c) for s, c in zip(("left", "right"), inks)}
            ends.update(glove="wrist", glove_ink=inks[0])
            accents.pop("elbow_glove", None)
            marks["short_pair"] = inks
    if ends["bare"] and d.get("tie") and "black tie" in words and "vest" in words:
        x, y = center.round().astype(int)
        half = round(0.055 * width)
        patch = pixels[max(y, 0) : y + round(0.22 * width), max(x - half, 0) : x + half]
        if patch.size:
            ink = np.median(patch, axis=(0, 1))
            if max(ink) < 85 and np.ptp(ink) < 24:
                d["tie"] = marks["vest"] = to_hex(ink.astype(int))
    if (
        ends["rolled"]
        and not info["features"].get("contrast_cuffs")
        and "shirt" in words
        and "pocket" in words
        and d["pockets"]
        and not (d.get("tie") or d.get("bow") or d.get("sailor") or d.get("high_collar"))
    ):
        m = a["local55"]["measurements"]
        ink = inner_fold(m, d["sleeve"])
        if ink:
            marks["lining"] = ink
            shades = [p["ink"] for arm in m.values() for p in arm["arm"][1:3] if p["ink"]]
            if len(shades) == 4 and all(
                distance(s, d["outer"]) < 92 and distance(s, d["inner"]) < 25 for s in shades
            ):
                d["sleeve"] = d["outer"] = to_hex(
                    np.median([rgb(s) for s in shades], 0).astype(int)
                )
            if "watch" in words:
                for side, h in hands.items():
                    if h["kind"] == "band":
                        marks["watch"] = side
    if (
        ends["bare"]
        and re.search(r"blouse|button.up", words)
        and re.search(r"white (?:collar|cuffs|trim)", words)
        and not re.search(r"sleeveless|halter|strapless", words)
        and any(4 <= (p["edge"] or 0) <= 13 and p["upper_cloth"] > 0.32 for p in profiles.values())
    ):
        ends["bare"] = False
        marks["cap"] = True
        if (
            not d.get("tie")
            and not d.get("bow")
            and not info.get("sailor")
            and d["scarf"] == "none"
            and not d.get("high_collar")
        ):
            bow = white_neck(pixels, mask, center, width)
            if bow:
                d["bow"] = marks["ribbon"] = bow
        side = accents.get("strap")
        if side and "watch" not in words:
            r, g, b = rgb(hands[side]["ink"])
            if r > g + 15 and g > b + 15:
                marks["bracelet"] = accents.pop("strap")
        if "bun" in caption["hair"].lower() and d["haircut"] == "bun" and d["fringe"] == "knot":
            info = dict(info, updo="bun")
    if (
        ends["bare"]
        and "tank" in words
        and "blue trim" in words
        and not (d.get("tie") or d.get("bow") or d.get("high_collar") or info.get("sailor"))
    ):
        y, x = np.ogrid[: art.height, : art.width]
        region = (abs(x - center[0]) < 0.45 * width) & (abs(y - center[1]) < 0.21 * width)
        pts = pixels[mask & region]
        if len(pts):
            blue = (pts[:, 2] > pts[:, 0] + 12) & (pts[:, 2] > pts[:, 1] + 4)
            if blue.sum() > 12 and 0.002 < blue.mean() < 0.23:
                marks["binding"] = to_hex(np.median(pts[blue], axis=0).astype(int))
    if not marks:
        return old, {}
    if (
        d["haircut"] == "waves"
        and d["fringe"] == "classic"
        and d["wear"] == "none"
        and not re.search(r"long|bob|braid", caption["hair"].lower())
    ):
        y, x = np.ogrid[: art.height, : art.width]
        sides = (abs(y - center[1]) < width * 0.14) & (abs(x - center[0]) < width * 0.32)
        collar = pixels[mask & sides]
        if (
            len(collar) > 50
            and np.mean(np.linalg.norm(collar - rgb(d["hair"]), axis=1) < 42) < 0.04
        ):
            d["fringe"] = "swept"
    return dict(
        base(d),
        version="5.6",
        handwear=hands,
        accents=accents,
        **ends,
        **{k: info[k] for k in ("sailor", "updo", "compact", "features")},
    ), marks


def paint(d, marks):
    skin = build(d)
    if not marks:
        return skin
    c = Canvas(skin, d)
    if marks.get("vest"):
        c.ink.update(_ramp(marks["vest"], "PQSTUV"))
        c.put(
            "body",
            "dahrshad dahSThad aadQSdaa ahaSTahd ahaQSahd adaPQada ahaahada ahaddhad aadadaaa ahaddaha dhaddahd dammmamd",
        )
        c.put(
            "jacket",
            ".hlTThl. ..hQSh.. ..dTSd.. ...ST... ...QS... ....P... ...j.... .hd.d.h. ...j.... ...d.... ..m..m.. .mm..mm.",
            clear=True,
        )
    if marks.get("lining"):
        c.ink.update(_ramp(marks["lining"], "PQSTUV"))
        for side in ("left", "right"):
            for face in RIM:
                c.put(side + "_arm", "STTS QSSQ", face, 5)
                c.put(side + "_sleeve", "TUTS SQSS", face, 5, side == "right")
        c.put(
            "body",
            "dahrshad ahassaha dahddhad dahahaaa adadhahd aahdhhad ahadhaad aadhaaaa aahdhaaa adhdaaad",
        )
        c.tile("jacket")[:10] = 0
        c.put(
            "jacket",
            "..hrrh.. ..dhhd.. .hhj.hh. .dd..dd. .ahj.ha. .dd..dd. ...j.... ...d.... ...j.... ...d....",
        )
        if marks.get("watch"):
            side = marks["watch"]
            c.put(side + "_sleeve", ".jc. .qj.", side, 8)
            c.put("jacket", "...cq... ...jc...", y=10)
    if marks.get("cap"):
        for side in ("left", "right"):
            for face in RIM:
                c.put(side + "_arm", "daha ahad qzzq rssr rrss", face, 0, side == "right")
                c.tile(side + "_sleeve", face)[:5] = 0
                c.put(side + "_sleeve", "daha ahad qzzq", face, 0, side == "right")
        if marks.get("ribbon"):
            c.ink.update(_ramp(marks["ribbon"], "PQSTUV"))
            c.put("body", "dharrhad aadTTdaa aahaahaa aadahdaa ahadahaa aahaddaa")
            c.put(
                "jacket",
                ".h.rr.h. ..TccT.. .U.QV.U. ..T..S.. ..S..T.. ...c.... ...d.... ...c.... ...d.... ...c....",
                clear=True,
            )
            if d["legs"] == "pleats" and not d["tights"] and not d["long_skirt"]:
                for side in ("left", "right"):
                    for face in RIM:
                        c.tile(side + "_pants", face)[6:10] = 0
                        c.put(side + "_leg", "rssr rsss sssr rrss", face, 6, side == "right")
        if marks.get("bracelet"):
            side = marks["bracelet"]
            for face in RIM:
                c.tile(side + "_sleeve", face)[8:10] = 0
                c.put(side + "_arm", "rssr sssr", face, 8)
                c.put(side + "_sleeve", "GGwG", face, 9)
    if marks.get("binding"):
        c.ink.update(_ramp(marks["binding"], "PQSTUV"))
        c.put("body", "ahrssrha haTrrTah SahaahaS dahhahhd")
        c.put("jacket", "Sh.rr.hS S.T..T.S T..TS..T Q......Q", clear=True)
        c.put("jacket", "S.STTS.S S......T Q......S", "back")
    out = Image.fromarray(c.pixels)
    result = audit(out)
    if any(result[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("Invalid UV coverage")
    return out
