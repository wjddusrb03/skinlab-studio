"""Optional post-review corrections. Inputs are pixels and measurements, never names or IDs."""

from copy import deepcopy
import re
import numpy as np
from PIL import Image

from .atelier58 import build, base
from .auto49 import extend
from .auto55 import distance
from .auto58 import hints, SIDES
from .blueprint import RIM
from .details import rgb
from .finish import audit
from .pilot57 import light_patch
from .reference import subject
from .stitch42 import Canvas, _ramp
from .wardrobe import to_hex


def pigmented(pixels, mask, point, radius, color):
    """Fraction of a local disc covered by the requested color."""
    x, y = np.rint(point).astype(int)
    r = max(2, round(radius))
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
        return 0
    y0, x0 = max(0, y - r), max(0, x - r)
    sl = np.s_[y0 : y + r + 1, x0 : x + r + 1]
    yy, xx = np.indices(mask[sl].shape)
    valid = mask[sl] & ((yy + y0 - y) ** 2 + (xx + x0 - x) ** 2 <= r * r)
    same = np.linalg.norm(pixels[sl] - rgb(color), axis=2) < 45
    return float(
        (valid & same).sum() / (max(1, ((yy + y0 - y) ** 2 + (xx + x0 - x) ** 2 <= r * r).sum()))
    )


def crossed_fingers(pixels, mask, arms, skin):
    """Look for both short gloves along the opposite upper arms, with skin at mid-forearm."""
    left, right = [arms[k] for k in SIDES]
    width = left[0, 0] - right[0, 0]
    if abs(width) < 24 or (left[2, 0] - right[2, 0]) / width >= -0.15:
        return
    colors = {}
    for side, opposite in zip(SIDES, SIDES[::-1]):
        shoulder, elbow, _ = arms[opposite]
        _, own, wrist = arms[side]
        axis = elbow - shoulder
        length = np.linalg.norm(axis)
        forearm = np.linalg.norm(wrist - own)
        if min(length, forearm) < 14 or np.linalg.norm(elbow - wrist) > length:
            return
        bare = [
            pigmented(pixels, mask, wrist + t * (own - wrist), forearm * 0.11, skin)
            for t in (0.25, 0.45, 0.65, 0.8)
        ]
        if sum(v > 0.48 for v in bare) < 2:
            return
        patches = [
            light_patch(pixels, mask, shoulder + t * axis, length * 0.20, 0.12)
            for t in (0.48, 0.59, 0.70, 0.81)
        ]
        valid = [rgb(v) for v in patches if v]
        if len(valid) < 2:
            return
        colors[side] = to_hex(np.median(valid, axis=0).astype(int))
    if distance(*colors.values()) < 51:
        return colors


def sports_bands(pixels, mask, arms, skin):
    """Recover near-white cloth dropped as background only between two skin anchors."""
    colors = {}
    for side in SIDES:
        _, elbow, wrist = arms[side]
        axis = elbow - wrist
        length = np.linalg.norm(axis)
        if length < 16:
            return
        # Skin on both sides of a band excludes white gloves, cuffs and background.
        for points in ((-0.27, -0.19, -0.13), (0.30, 0.39, 0.48)):
            if (
                max(pigmented(pixels, mask, wrist + t * axis, 0.095 * length, skin) for t in points)
                < 0.50
            ):
                return
        normal = np.array([-axis[1], axis[0]])
        swatches = []
        for t in np.linspace(-0.11, 0.27, 13):
            xy = wrist + t * axis + np.linspace(-0.10, 0.10, 15)[:, None] * normal
            x, y = np.unique(np.rint(xy).astype(int), axis=0).T
            if (
                len(x) < 3
                or min(x) < 0
                or max(x) >= mask.shape[1]
                or min(y) < 0
                or max(y) >= mask.shape[0]
            ):
                continue
            p = pixels[y, x]
            pale = (p.min(1) > 171) & (p.mean(1) < 253) & (np.ptp(p, axis=1) < 28)
            if pale.mean() > 0.55:
                swatches.append(np.median(p[pale], axis=0))
        if len(swatches) < 3:
            return
        colors[side] = to_hex(np.median(swatches, axis=0).astype(int))
    if distance(*colors.values()) < 35:
        return colors


def exposed(pixels, mask, skin):
    n = len(mask)
    for lo, hi in ((0.76, 0.82), (0.82, 0.88), (0.88, 0.92)):
        part = slice(round(lo * n), round(hi * n))
        points = pixels[part][mask[part]]
        if len(points) < 24 or (np.linalg.norm(points - rgb(skin), axis=1) < 36).mean() < 0.60:
            return False
    return True


def unpack(old, info):
    return dict(
        base(extend(old)),
        version="5.8",
        **info["ends"],
        **{
            k: deepcopy(info[k])
            for k in (
                "handwear",
                "accents",
                "features",
                "updo",
                "compact",
                "sailor",
                "finishing",
                "tailoring",
            )
        },
    )


def folded_lining(d, samples, profiles, words):
    """A bounded bright cuff with a darker upper sleeve and an exposed forearm."""
    if len(samples) != 2 or len(profiles) != 2 or d["rolled"] or d["bare"] or d["glove"] == "long":
        return
    if d["features"].get("trim") or d["accents"].get("piping") or d["finishing"].get("cap"):
        return
    if not re.search(r"roll(?:ed)?[ -]?(?:up|sleeve)|button[ -]up|jumpsuit", words):
        return
    if "short sleeve" in words or "short-sleeve" in words:
        return
    picked = []
    for side in SIDES:
        sample = samples[side]
        line = profiles[side]
        if not sample["reliable"] or line["forearm"] < 0.65 or line["upper_cloth"] < 0.54:
            return
        cells = sample["arm"]
        options = []
        for i in (4, 5):
            ink = cells[i]["ink"]
            if (
                not ink
                or distance(ink, d["skin"]) < 42
                or np.mean(rgb(ink)) - np.mean(rgb(d["outer"])) < 26
            ):
                continue
            if (
                cells[i + 1]["skin"] > 0.6
                and cells[i + 2]["skin"] > 0.6
                and cells[i - 1]["ink"]
                and distance(cells[i - 1]["ink"], d["outer"]) < 64
            ):
                options.append(ink)
        if not options:
            return
        picked.append(options[0])
    if distance(*picked) < 26:
        return to_hex(np.mean([rgb(v) for v in picked], axis=0).astype(int))


def bilateral_gloves(d, samples, lines):
    if d["arm_length"] != "long" or d["rolled"] or len(samples) != 2 or len(lines) != 2:
        return
    colors = {}
    for side in SIDES:
        s = samples[side]
        p = s["palm"]
        if (
            not s["reliable"]
            or not s.get("knuckles")
            or p["skin"] > 0.05
            or p["light"] < 0.52
            or not p["ink"]
            or np.ptp(rgb(p["ink"])) > 23
            or min(rgb(p["ink"])) < 160
            or lines[side]["end_cloth"] < 0.85
            or distance(d["sleeve"], p["ink"]) < 110
        ):
            return
        colors[side] = p["ink"]
    if distance(*colors.values()) < 26:
        return colors


def dark_strap(pixels, mask, arm, skin):
    _, elbow, wrist = arm
    axis = elbow - wrist
    length = np.linalg.norm(axis)
    if length < 20:
        return
    if (
        min(pigmented(pixels, mask, wrist + t * axis, length * 0.08, skin) for t in (-0.23, 0.23))
        < 0.46
    ):
        return
    normal = np.array([-axis[1], axis[0]])
    center = []
    for t in (-0.08, -0.04, 0, 0.04, 0.08):
        xy = wrist + t * axis + np.linspace(-0.105, 0.105, 11)[:, None] * normal
        x, y = np.unique(np.rint(xy).astype(int), axis=0).T
        if min(x) < 0 or min(y) < 0 or max(x) >= mask.shape[1] or max(y) >= mask.shape[0]:
            continue
        p = pixels[y, x]
        dark = (
            mask[y, x]
            & (p.mean(1) < min(102, np.mean(rgb(skin)) * 0.66))
            & (np.ptp(p, axis=1) < 54)
        )
        if dark.sum() >= 0.50 * len(p):
            center.append(np.median(p[dark], axis=0))
    if len(center) >= 2:
        return to_hex(np.median(center, axis=0).astype(int))


def collar_light(pixels, mask, arms):
    a, b = [arm[0] for arm in arms.values()]
    w = abs(a[0] - b[0])
    if w < 24:
        return
    x, y = (a + b) / 2
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    roi = mask & (abs(xx - x) < w * 0.32) & (yy > y) & (yy < y + w * 0.52)
    pale = roi & (pixels.min(2) > 174) & (np.ptp(pixels, axis=2) < 32)
    if pale.sum() < 0.06 * roi.sum() or min((pale & (xx < x)).sum(), (pale & (xx > x)).sum()) < max(
        3, roi.sum() * 0.01
    ):
        return
    return to_hex(np.median(pixels[pale], axis=0).astype(int))


def refine(pic, old, a, pose, info):
    if not pose or a["description"]["framing"] != "full":
        return old, {}
    pic, mask = subject(pic)
    if list(pic.size) != pose["size"]:
        raise ValueError("Pose dimensions differ")
    pixels = np.asarray(pic.convert("RGB"), float)
    arms = {s: np.asarray(pose["joints"][s], float)[:3, :2] for s in SIDES}
    words = hints(a)
    d = unpack(old, info)
    trim = d["tailoring"]
    hand = d["handwear"]
    hair = (a["description"]["hair"] + " " + a.get("focus", {}).get("cut", "")).lower()
    marks = {}
    samples = a["local55"]["measurements"]
    profiles = info["profiles"]
    lining = folded_lining(d, samples, profiles, words)
    if lining:
        d.update(rolled=True, arm_length="long")
        trim["welt"] = marks["fold"] = lining
        if not any(h["kind"] for h in hand.values()):
            straps = {s: dark_strap(pixels, mask, arms[s], d["skin"]) for s in SIDES}
            if sum(bool(v) for v in straps.values()) == 1:
                side = next(s for s in SIDES if straps[s])
                hand[side].update(kind="band", ink=straps[side])
                d["accents"]["strap"] = marks["strap"] = side
                d["finishing"].update(watch=side, lining=lining)
                trim.pop("welt")
        if d["top"] == "tee" and "button" in words and not (d["tie"] or d["bow"] or d["sailor"]):
            d["top"] = "shirt"
    if not any(h["kind"] for h in hand.values()):
        pair = bilateral_gloves(d, samples, profiles)
        if pair:
            for side, ink in pair.items():
                hand[side].update(kind="wrist", ink=ink)
            d.update(glove="wrist", glove_ink=pair["left"])
            trim["palms"] = marks["light_gloves"] = pair
    if (
        d["bare"]
        and d["glove"] == "long"
        and "blouse" in words
        and "bow" in words
        and not any(d.get(k) for k in ("sailor", "bow", "tie", "high_collar"))
        and d["top"] == "tee"
        and not d["finishing"].get("binding")
        and not trim.get("gold")
    ):
        light = collar_light(pixels, mask, arms)
        if light:
            d.update(bare=False, bow=light)
            d["finishing"].update(cap=True, ribbon=light)
            marks["ribbon"] = light
    if (
        d["rolled"]
        and d["top"] == "shirt"
        and "suspenders" in words
        and not d["tie"]
        and not d["bow"]
        and not d["sailor"]
        and "blue" in words
    ):
        marks["suspenders"] = True
        if "short" in hair and d["haircut"] == "waves" and d["wear"] == "specs":
            marks["crop"] = True
    if (
        d["bare"]
        and "white glove" in words
        and not trim.get("palms")
        and not d["finishing"].get("short_pair")
        and not any(h["kind"] == "band" for h in hand.values())
    ):
        colors = crossed_fingers(pixels, mask, arms, d["skin"])
        if colors:
            for side, ink in colors.items():
                hand[side].update(kind="wrist", ink=ink)
            d["accents"].pop("elbow_glove", None)
            trim.pop("opera", None)
            d.update(glove="wrist", glove_ink=colors["left"])
            trim["palms"] = marks["fingers"] = colors
    if (
        d["bare"]
        and (
            re.search(r"wrist[ -]?bands|sweat[ -]?bands", words)
            or (trim.get("side_stripe") and d["finishing"].get("binding"))
        )
        and not any(h["kind"] for h in hand.values())
    ):
        colors = sports_bands(pixels, mask, arms, d["skin"])
        if colors:
            for side, ink in colors.items():
                hand[side].update(kind="band", ink=ink)
            trim["bands"] = marks["bands"] = colors
    if (
        d["legs"] == "pleats"
        and not d["long_skirt"]
        and d["tights"]
        and min(rgb(d["tights"])) > 185
        and not re.search("tights|stockings|socks", words)
        and exposed(pixels, mask, d["skin"])
    ):
        d["tights"] = None
        trim["calf"] = marks["calf"] = True
    if (
        d["haircut"] == "waves"
        and d["wear"] == "none"
        and "wavy" in hair
        and "shoulder" in hair
        and d["fringe"] in ("swept", "part")
    ):
        marks["waves"] = True
    if trim.get("chignon") and "high bun" in hair:
        marks["bun"] = True
    if (
        d["rolled"]
        and d["top"] == "shirt"
        and d["pockets"]
        and not trim.get("flaps")
        and not (d["tie"] or d["bow"] or d["sailor"] or d["double_buttons"])
        and "shirt" in words
        and "pockets" not in words
        and not marks.get("suspenders")
    ):
        marks["pocket"] = True
    if marks.get("bands") and d["finishing"].get("binding"):
        marks["seam"] = d["finishing"]["binding"]
    return (d, marks) if marks else (old, {})


def paint(d, marks):
    skin = build(d)
    if not marks:
        return skin
    c = Canvas(skin, d)
    if marks.get("pocket"):
        c.put("body", "dharrhad ahdrrdha dahasdaa aadahaaa", y=0)
        c.tile("jacket")[:10] = 0
        c.put(
            "jacket",
            ".lh..hl. .hd..dh. ..h.dh.. ...q.hhh ...d.dad ...c..md ...d.... ....a... ...q.... ...d....",
        )
    if marks.get("suspenders"):
        c.ink.update(_ramp("#343851", "PQSTUV"))
        c.tile("jacket")[:10] = 0
        c.put(
            "body",
            "hddrrddh aaarrhaa aahadaha aadhhaaa haadadaa aadahhad ahahaada haadahaa adahhaaa haahahaa",
        )
        c.put(
            "jacket",
            ".S....S. .T....S. .S....Q. .S....S. .Q....S. .G....G. .Q....Q. .P....P. .Y....Y. .G....G.",
        )
        if marks.get("crop"):
            c.tile("jacket", "back")[:10] = 0
            c.put(
                "body",
                "ahaddaha dahahhaa aadahhad ahahaada haadahaa adahhaaa haahahaa adahhaaa haahahaa ahdahada",
                "back",
            )
            c.put(
                "jacket",
                ".S....S. .T....S. .S....Q. ..S..S.. ..Q..T.. ...SS... ...SS... ...Y.... ...G....",
                "back",
            )
    if (
        (marks.get("waves") or marks.get("ribbon"))
        and d.get("bow")
        and d["finishing"].get("ribbon")
    ):
        c.put("jacket", "...q.... ...d.... ...q.... ...d....", y=6)
        c.put("jacket", "ttuuuutu uufuuuuf", y=10)
    if marks.get("bun"):
        c.put(
            "hat",
            "..4553.. .343243. .231121. ..0000.. 12....21 23312322 .122231. ..1111..",
            "back",
            clear=True,
        )
        c.put("hat", "..4553.. .343243. .232132. ..1011.. ..0000..", "top", y=2, clear=True)
        for side in SIDES:
            c.put("hat", "....453. .2.34241 23..100.", side, flip=side == "right")
    if marks.get("waves"):
        c.put("head", "33223442 23214223 211rss22 2rsssss1")
        c.put(
            "hat",
            "33245423 45322134 352..124 21....22 2......3 1......2 21.....1 .2....1.",
            clear=True,
        )
        for side in SIDES:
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
        c.put("jacket", ".12..21. ..1..1..", "back")
    if marks.get("seam"):
        c.ink.update(_ramp(marks["seam"], "PQSTUV"))
        for side in SIDES:
            c.put(
                "jacket", ".T.. .S.. .Q.. .S.. .T.. .S.. .Q.. .S.. .Q..", side, 3, side == "right"
            )
    out = Image.fromarray(c.pixels)
    stats = audit(out)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("Unexpected UV coverage")
    return out
