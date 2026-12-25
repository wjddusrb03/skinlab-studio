"""Post-evaluation study of hand overlap, back hair, and small clothing details."""

from copy import deepcopy
import re

import numpy as np
from PIL import Image

from .atelier57 import build, base
from .auto42 import _affirmative
from .auto49 import extend
from .auto55 import distance
from .blueprint import RIM
from .details import rgb
from .finish import audit
from .reference import subject
from .stitch42 import Canvas, _ramp
from .wardrobe import to_hex


def light_patch(pixels, mask, point, radius, minimum=0.12):
    """A white object supported by foreground and by the area of the probe."""
    if radius < 2:
        return
    cx, cy = point
    x, y = int(round(cx)), int(round(cy))
    x0, y0 = max(0, x - int(radius)), max(0, y - int(radius))
    x1, y1 = min(mask.shape[1], x + int(radius) + 1), min(mask.shape[0], y + int(radius) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    support = mask[y0:y1, x0:x1] & ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2)
    values = pixels[y0:y1, x0:x1][support]
    if len(values) < 0.45 * np.pi * radius**2:
        return
    light = values[(values.min(1) > 175) & (np.ptp(values, axis=1) < 24)]
    if len(light) >= max(7, minimum * np.pi * radius**2):
        return to_hex(np.median(light, axis=0).astype(int))


def crossed_palms(pixels, mask, arms):
    """Crossed fingers often lie on the opposite upper arm, beyond the wrist joint."""
    left, right = arms.values()
    span = left[0, 0] - right[0, 0]
    if abs(span) < 24 or (left[2, 0] - right[2, 0]) / span > -0.15:
        return
    colors = {}
    for side, other in (("left", "right"), ("right", "left")):
        shoulder, elbow, _ = arms[other]
        wrist = arms[side][2]
        length = np.linalg.norm(elbow - shoulder)
        center = shoulder + 0.60 * (elbow - shoulder)
        if np.linalg.norm(center - wrist) > length:
            return
        ink = light_patch(pixels, mask, center, 0.24 * length, 0.16)
        if not ink:
            return
        colors[side] = ink
    if distance(*colors.values()) < 30:
        return colors


def long_cuff(pixels, mask, arm):
    _, elbow, wrist = arm
    radius = np.linalg.norm(wrist - elbow) * 0.14
    swatches = [light_patch(pixels, mask, xy, radius, 0.10) for xy in np.linspace(wrist, elbow, 9)]
    if sum(bool(c) for c in swatches) >= 6 and any(swatches[-3:]):
        return to_hex(np.median([rgb(c) for c in swatches if c], axis=0).astype(int))


def band_color(samples):
    """Look for cloth above an uncovered palm. Never use white fingers as a band."""
    if len(samples) != 2:
        return
    colors = {}
    for side, sample in samples.items():
        cells = sample["arm"]
        tips = [p.get("ink") for p in cells[-2:]]
        if (
            not sample["reliable"]
            or len(cells) < 8
            or sample["palm"]["skin"] < 0.52
            or cells[-3]["skin"] < 0.45
            or not all(tips)
        ):
            return
        vals = np.array([rgb(x) for x in tips])
        if vals.min() < 165 or np.ptp(vals, axis=1).max() > 28:
            return
        colors[side] = to_hex(vals.mean(0).astype(int))
    if distance(*colors.values()) < 32:
        return colors


def stripes(pixels, mask):
    """Require long, narrow bands along both edges of the lower garment."""
    h, w = mask.shape
    section = slice(round(0.59 * h), round(0.84 * h))
    p = pixels[section]
    m = mask[section]
    white = (p.min(2) > 184) & (np.ptp(p, axis=2) < 25) & m
    if white.sum() > 0.20 * m.sum():
        return False
    for side in (1, -1):
        edge = np.argmax(m[:, ::side], axis=1)
        near = np.arange(w)[None, :] - edge[:, None] < w * 0.10
        if (white[:, ::side] & near).any(1).mean() < 0.60:
            return False
    return True


def refine(pic, old, a, pose, info):
    if not pose or a["description"]["framing"] != "full":
        return old, {}
    desc = a["description"]
    words = " ".join(
        _affirmative(t)
        for t in (desc["top"], desc["accessory"], a.get("focus", {}).get("detail", ""))
    )
    arms = {k: np.asarray(pose["joints"][k], float)[:3, :2] for k in ("left", "right")}
    left, right = arms.values()
    span = abs(left[0, 0] - right[0, 0])
    if span < 24:
        return old, {}
    art, mask = subject(pic)
    pixels = np.asarray(art.convert("RGB"), float)
    if list(art.size) != pose["size"]:
        raise ValueError("Pose and source frames differ")
    d = dict(
        base(extend(old)),
        version="5.7",
        **info["ends"],
        **{
            k: deepcopy(info[k])
            for k in ("handwear", "accents", "features", "updo", "compact", "sailor", "finishing")
        },
    )
    hand = d["handwear"]
    marks = {}
    if (
        d["bare"]
        and "white gloves" in words
        and all(not h["kind"] for h in hand.values())
        and "short_pair" not in d["finishing"]
    ):
        colors = crossed_palms(pixels, mask, arms)
        if colors:
            for k, ink in colors.items():
                hand[k].update(kind="wrist", ink=ink)
            d.update(glove="wrist", glove_ink=colors["left"])
            marks["palms"] = colors
    if (
        d["bare"]
        and "vest" in words
        and "gold buttons" in words
        and d.get("tie")
        and not re.search(r"double[ -]breasted|two rows", words)
    ):
        d["double_buttons"] = False
        marks["gold"] = True
    if d["finishing"].get("waves"):
        # Inspect the shoulder line before removing residual hair on the jacket.
        x, y = (left[0] + right[0]) / 2
        yy, xx = np.ogrid[: art.height, : art.width]
        area = mask & (abs(yy - y) < span * 0.12) & (abs(xx - x) < span * 0.47)
        tones = pixels[area]
        if len(tones) > 80 and (np.linalg.norm(tones - rgb(d["hair"]), axis=1) < 36).mean() < 0.08:
            marks["nape"] = True
    if d["pockets"] and "denim" in words and d["finishing"].get("lining"):
        marks["flaps"] = True
    if d["arm_length"] == "short" and "glove" in words and "long" in words:
        for side, h in hand.items():
            if h["kind"] != "wrist" or d["finishing"].get("short_pair"):
                continue
            ink = long_cuff(pixels, mask, arms[side])
            if ink and distance(ink, h["ink"]) < 54:
                h.update(kind="long", ink=ink)
                d.update(glove="long", glove_ink=ink)
                marks["opera"] = side
    if (
        d["bow"]
        and not d["bare"]
        and d["arm_length"] == "short"
        and "blouse" in words
        and re.search("white (?:bow|ribbon)", words)
        and any(p.get("trim") and min(rgb(p["trim"])) > 180 for p in info["profiles"].values())
    ):
        marks["edging"] = d["bow"]
        if d["accents"].get("strap") and "watch" not in words:
            side = d["accents"]["strap"]
            r, g, b = rgb(hand[side]["ink"])
            if r > g + 12 and g > b + 12:
                marks["bangle"] = d["accents"].pop("strap")
        if (
            "bun" in a.get("focus", {}).get("tied", "")
            and d["fringe"] == "knot"
            and d["haircut"] == "bun"
        ):
            d["updo"] = "bun"
            marks["chignon"] = True
    if (
        d["legs"] == "pleats"
        and not d["tights"]
        and not d["long_skirt"]
        and re.search("knee.length", a.get("focus", {}).get("lower", ""))
    ):
        marks["calf"] = True
    if re.search(r"navy|blue", desc["shoes"].lower()) and distance(d["skin"], d["shoe"]) < 45:
        feet = pixels[mask & (np.arange(art.height)[:, None] > 0.94 * art.height)]
        blue = feet[(feet[:, 2] > feet[:, 0] + 15) & (feet.mean(1) < 115)]
        if len(blue) > max(20, len(feet) * 0.22):
            d["shoe"] = marks["shoe"] = to_hex(np.median(blue, axis=0).astype(int))
    if d["bare"] and "wristband" in words and not any(t["kind"] for t in hand.values()):
        pair = band_color(a["local55"]["measurements"])
        if pair:
            for k, v in pair.items():
                hand[k].update(kind="band", ink=v)
            marks["bands"] = pair
    if re.search("track pants|sweatpants", desc["bottom"].lower()) and stripes(pixels, mask):
        marks["side_stripe"] = True
    style = (desc["hair"] + " " + a.get("focus", {}).get("cut", "")).lower()
    if (
        old["haircut"] == "bob"
        and old.get("fringe") == "classic"
        and old["wear"] == "none"
        and "wavy" in style
        and "short" in style
    ):
        marks["wave_bob"] = True
    if d["haircut"] == "coils" and "curly" in style and d["wear"] == "none":
        marks["curls"] = True
    if not marks:
        return old, {}
    return d, marks


def paint(d, marks):
    skin = build(d)
    if not marks:
        return skin
    c = Canvas(skin, d)
    if marks.get("wave_bob"):
        c.put("head", "23222232 34221234 3321ss23 22rsssr1")
        c.put(
            "hat",
            "33245423 34452143 4531..25 32....14 2......2 1......3 21.....1 .2......",
            clear=True,
        )
        for side in ("left", "right"):
            c.put(
                "hat",
                "24435434 33542323 45322334 34135442 23.43321 23.21232 124.3431 .12121.1",
                side,
                flip=side == "right",
                clear=True,
            )
        c.put(
            "hat",
            "34433324 53545453 34234235 43353342 23534523 34123431 23234122 .12.21.1",
            "back",
            clear=True,
        )
    if marks.get("gold"):
        c.ink.update(_ramp(d["tie"], "PQSTUV"))
        c.put("body", "dazrszad ahzSSzha dahQShaa ahdTShda adaQSada aadPQdaa")
        c.put(
            "jacket",
            ".hz..zh. .mq..qm. .lh..hl. ..h..h.. ...TT... ....m... ...G.... ....d... ...G.... ....m... ...G.... .mm..mm.",
            clear=True,
        )
    if marks.get("palms"):
        for side, ink in marks["palms"].items():
            c.ink.update(_ramp(ink, "PQSTUV"))
            for face in RIM:
                c.put(side + "_arm", "STTS TUTT QSSQ", face, 9)
                c.put(side + "_sleeve", "QSTQ TTUT STSS", face, 9, side == "right")
    if marks.get("nape"):
        c.put(
            "body",
            "dhaddhad dahhahad ahaddaha aahahdaa daahhaad adahahaa aahaahda dahahaaa daahahad aadahada",
            "back",
        )
        c.tile("jacket", "back")[:10] = 0
        c.put(
            "jacket",
            ".dahhad. ..dddd.. aahaaaha .d....d. ..a..a.. .h....h. ..h..h.. ..d...a. .a...d.. .m..d...",
            "back",
        )
        c.put("head", "22322212 12122211 rrr11rrr", "back", 5)
        c.put("hat", "24.334.2 .1221.12 ...1....", "back", 4)
        c.put("hat", "3.443.53 54.25542 4.23.4.3")
    if marks.get("curls") or marks.get("nape"):
        c.put("hat", "3.541.43 45325425 2.31.432 .1..2.1.")
        c.put(
            "hat",
            ".32..3.. 34234243 .2541254 24324532 .4224323 32534343 231.232. .42..2..",
            "top",
            clear=True,
        )
        for side in ("left", "right"):
            c.put("hat", "3.234.23 24343542 43521435 .2343212 2..1.23.", side, flip=side == "right")
        c.put("hat", "..3.244. 34242523 23523254 43134522", "back")
    if marks.get("flaps"):
        c.put(
            "jacket",
            ".hr..rh. .hd..dh. ...q.... hhh..hhh dcdj.dcd .ad..da. ...c.... ...d.... ...j.... ...d....",
        )
    if marks.get("edging"):
        c.ink.update(_ramp(marks["edging"], "PQSTUV"))
        for side in ("left", "right"):
            for face in RIM:
                c.tile(side + "_sleeve", face)[:6] = 0
                c.put(side + "_arm", "daha ahad SUTS rssr rrss rssr", face)
                c.put(side + "_sleeve", "daha ahad TUST", face, flip=side == "right")
        c.put("body", "dharrhad aadTTdaa aahaahaa aadahdaa ahadahaa aahaddaa")
        c.put(
            "jacket",
            ".h.rr.h. ..TcST.. .U.QV.U. ..T..S.. ..S..T.. ...q.... ...d.... ...q.... ...d.... ...q....",
            clear=True,
        )
    if marks.get("bangle"):
        side = marks["bangle"]
        for face in RIM:
            c.tile(side + "_sleeve", face)[8:10] = 0
            c.put(side + "_arm", "rssr sssr", face, 8)
            c.put(side + "_sleeve", "GGwG", face, 9)
    if marks.get("chignon"):
        c.put("head", "21111122 32100123 22rssr12 2rssssr1")
        c.put("hat", "..3543.. ..1021.. .32..23. 32....23 2......1", clear=True)
        c.put(
            "hat",
            "..4543.. .342341. .231232. ..0000.. .312243. 23312322 .122231. ..1111..",
            "back",
            clear=True,
        )
        c.put("hat", "..2332.. .234543. .314431. .233341. ..0000..", "top", 2, clear=True)
    if marks.get("calf"):
        for side in ("left", "right"):
            for face in RIM:
                c.tile(side + "_pants", face)[6:10] = 0
                c.put(side + "_leg", "rssr rsss sssr rrss", face, 6, side == "right")
    if marks.get("side_stripe"):
        for side in ("left", "right"):
            c.put(
                side + "_pants",
                "..q. ..w. ..q. ..w. ..w. ..z. ..q. ..w. ..q.",
                side,
                1,
                side == "right",
            )
    out = Image.fromarray(c.pixels)
    result = audit(out)
    if any(result[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("Invalid UV coverage")
    return out
