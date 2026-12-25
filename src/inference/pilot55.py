"""Opt-in experiments after freezing 5.5. No reference IDs or external lookups."""

import re
from copy import deepcopy
import numpy as np
from PIL import Image
from src.inference.atelier54 import base
from src.inference.atelier55 import build
from src.inference.auto49 import extend
from src.inference.auto55 import distance
from src.inference.auto42 import _affirmative
from src.inference.blueprint import RIM
from src.inference.details import rgb
from src.inference.finish import audit
from src.inference.reference import subject
from src.inference.stitch42 import Canvas, _ramp
from src.inference.wardrobe import to_hex


def band(pixels, mask, joints, jewelry=False):
    # Scan thin lines across the arm. A wrist accessory needs a narrow
    # contrast peak, flanked by similarly coloured skin on both sides.
    e, w = np.array(joints)[1:3, :2]
    v = w - e
    n = np.array([-v[1], v[0]])
    steps = np.linspace(0.74, 1.15, 23)
    grid = e + steps[:, None, None] * v + np.linspace(-0.09, 0.09, 11)[:, None] * n
    x, y = np.rint(grid).astype(int).transpose(2, 0, 1)
    if x.min() < 0 or x.max() >= pixels.shape[1] or y.min() < 0 or y.max() >= pixels.shape[0]:
        return
    ink = np.median(pixels[y, x], axis=1)
    skin = np.median(ink[:4], axis=0)
    if np.linalg.norm(skin - np.median(ink[-3:], axis=0)) > 42:
        return
    contrast = (skin - ink).mean(axis=1)
    hits = (contrast > (23 if jewelry else 42)) & (mask[y, x].mean(axis=1) > 0.80)
    spans = np.flatnonzero(np.diff(np.r_[False, hits, False])).reshape(-1, 2)
    for start, stop in spans:
        if 2 <= stop - start <= 9 and 4 <= start and stop <= 21:
            mid = np.median(ink[start:stop], axis=0).astype(int)
            return "#DEA73A" if jewelry else to_hex(mid)


def refine(pic, old, a, pose, info):
    ms = info["measurements"]
    if not ms or not pose:
        return old, {}
    desc = a["description"]
    words = " ".join(
        _affirmative(s)
        for s in (desc["top"], desc["accessory"], a.get("focus", {}).get("detail", ""))
    )
    features = {}
    d = extend(old)
    ends = info["ends"].copy()
    hands = deepcopy(info["handwear"])
    f = dict(info["features"])
    art, mask = subject(pic)
    pixels = np.asarray(art.convert("RGB"), float)
    joints = pose["joints"]
    # A distant wrist that crosses the opposite elbow may be sampling the
    # other forearm. Corroborate by colour at the actual contact point.
    l, r = (np.asarray(joints[s]) for s in ("left", "right"))
    crossed = (l[0, 0] - r[0, 0]) * (l[2, 0] - r[2, 0]) < 0
    if crossed and "gloves" in words:
        for side, other in [("left", "right"), ("right", "left")]:
            item = hands[other]
            if item["kind"] != "wrist" or hands[side]["kind"] or not ms[side]["reliable"]:
                continue
            if ms[side]["confidence"] < 0.60 and any(
                p["ink"] and distance(p["ink"], item["ink"]) < 56 for p in ms[other]["arm"][1:4]
            ):
                hands[side] = item.copy()
                features["crossed"] = True

    for side, m in ms.items():
        if not (m["knuckles"] and m["reliable"] and m["confidence"] > 0.55):
            continue
        arm = m["arm"]
        palm = m["palm"]
        if (
            not hands[side]["kind"]
            and ends["bare"]
            and (
                min(p["light"] for p in arm[4:8]) > 0.65
                and palm["light"] > 0.30
                and palm["skin"] < 0.10
                and min(p["skin"] for p in arm[:2]) > 0.5
            )
        ):
            hands[side] = dict(kind="long", ink=arm[5]["ink"])
            features["elbow_glove"] = side
        if (
            not hands[side]["kind"]
            and (ends["rolled"] or ends["arm_length"] == "short")
            and (palm["skin"] > 0.46 and min(p["skin"] for p in arm[6:8]) > 0.55)
        ):
            gold = "bracelet" in words and "gold" in words
            ink = band(pixels, mask, joints[side], gold)
            if ink:
                hands[side] = dict(kind="band", ink=ink)
                features["bracelet" if gold else "strap"] = side
    if ends["rolled"] and not f.get("contrast_cuffs") and min(rgb(d["sleeve"])) < 222:
        if all(
            m["reliable"] and max(p["light"] for p in m["arm"][3:6]) > 0.58 for m in ms.values()
        ):
            f["contrast_cuffs"] = features["cuffs"] = True
    if (
        ends["arm_length"] == "short"
        and not ends["bare"]
        and not d.get("sailor")
        and re.search(r"white (?:trim|piping|edging)", words)
        and ("button" in words or "pocket" in words)
        and not d.get("tie")
        and not d.get("bow")
    ):
        features["piping"] = True
    # The pleated skirt and necktie patterns already define a waistline.
    # Add a belt only when the central horizontal stripe supports the caption.
    if "belt" in words and not d.get("tie") and not d.get("bow"):
        center = pixels[
            int(0.30 * art.height) : int(0.435 * art.height),
            int(0.34 * art.width) : int(0.66 * art.width),
        ]
        if center.size:
            strip = np.median(center, axis=1)
            red, green, blue = strip.T
            bright = (strip.min(1) > 215) & (np.ptp(strip, axis=1) < 25)
            brown = (red - green > 21) & (green > blue) & (red < 148) & (blue > 24)
            if "white belt" in words and 0.04 < bright.mean() < 0.35:
                features["belt"] = to_hex(np.median(strip[bright], axis=0).astype(int))
            if "brown belt" in words and d["legs"] != "pleats" and 0.035 < brown.mean() < 0.33:
                features["belt"] = to_hex(np.median(strip[brown], axis=0).astype(int))
    if (
        d["top"] == "shirt"
        and ends["rolled"]
        and not d.get("tie")
        and not d.get("bow")
        and "pocket" in words
        and features.get("belt")
    ):
        features["shirt"] = True
    low = slice(round(0.835 * art.height), round(0.90 * art.height))
    cells = pixels[low][mask[low]]
    if len(cells) > 18:
        calf = to_hex(np.median(cells, axis=0).astype(int))
        if (
            d.get("footwear") == "boots"
            and not f.get("boots")
            and d["legs"] != "pleats"
            and distance(d["shoe"], calf) < 24
            and distance(d["cloth"], calf) > 31
        ):
            f["boots"] = features["boots"] = True
        if (
            d.get("legs") == "pleats"
            and not d.get("long_skirt")
            and (not d.get("tights") or distance(d["tights"], d["cloth"]) < 18)
            and distance(d["skin"], calf) < 23
        ):
            hem = slice(round(0.72 * art.height), round(0.78 * art.height))
            fabric = pixels[hem][mask[hem]]
            if (
                len(fabric) > 18
                and distance(d["cloth"], to_hex(np.median(fabric, axis=0).astype(int))) < 27
            ):
                d = dict(d, long_skirt=True, tights=None)
                f["calf"] = features["hem"] = True
    if not features:
        return old, {}
    glove = next((h for k in ("long", "wrist") for h in hands.values() if h["kind"] == k), {})
    ends.update(glove=glove.get("kind"), glove_ink=glove.get("ink"))
    new = dict(
        base(d) if d.get("version") != "5.5" else d,
        version="5.5",
        **ends,
        compact=info["compact"],
        sailor=info["sailor"],
        updo=info["updo"],
        features=f,
        handwear=hands,
    )
    return new, features


def paint(d, features):
    image = build(d)
    if not features:
        return image
    c = Canvas(image, d)
    if features.get("shirt"):
        c.put(
            "body",
            "dahrshad ahassaha dahddhad dahahaaa adadhahd aahdhhad ahadhaad aadhaaaa aahdhaaa adhdaaad",
        )
        c.put(
            "jacket",
            "..hrrh.. ..dhhd.. ...c.... ...d.hh. ...q.dd. ...d.... ...q.... ...d.... ...q.... ...d....",
            clear=True,
        )
    if features.get("piping"):
        c.put(
            "body",
            "aarssraa adqssqaa aaazzaha aahdhaaa adadhaad aaadahaa aaadahaa aaadhaaa aahdhaaa aaaddaaa ahadhaaa adadaaad",
        )
        c.put(
            "jacket",
            ".w.rr.w. .qw..wq. ..czz... ...w.... ...c.qqq ...w.... ...m.... ...w.... ...m.... ...w.... ...q.... ...q....",
            clear=True,
        )
        for side in ("left", "right"):
            for plane in RIM:
                c.put(side + "_sleeve", "qwwq", plane, 2)
                c.put(side + "_arm", "qzzq", plane, 2)
    if features.get("belt"):
        c.ink.update(_ramp(features["belt"], "PQSTUV"))
        waist = 9 if d.get("long_skirt") else 10
        for face in RIM:
            pattern = (
                "STTGGTTS QSSGGSQP"
                if face == "front"
                else "STTSTTTS QSSQSSSQ"
                if face == "back"
                else "STTS QSSQ"
            )
            c.put("body", pattern, face, waist)
            c.put("jacket", pattern, face, waist)
        c.put(
            "jacket",
            "...qq... ...cc..." if features.get("strap") else "...Gw... ...GG...",
            "front",
            waist,
        )
    if features.get("strap"):
        side = features["strap"]
        c.put(side + "_sleeve", ".cq. .jc.", side, 8)
    if features.get("bracelet"):
        side = features["bracelet"]
        for face in RIM:
            c.tile(side + "_sleeve", face)[8:10] = 0
            c.put(side + "_arm", "rssr sssr", face, 8)
            c.put(side + "_sleeve", "GGwG", face, 9)
    out = Image.fromarray(c.pixels)
    stats = audit(out)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("Invalid UV coverage")
    return out
