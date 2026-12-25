"""Independent corrections for sleeve type and accessories, preserving the 5.7 fallback."""

from copy import deepcopy
import re

import numpy as np

from .atelier57 import base
from .auto42 import _affirmative
from .auto49 import extend
from .auto52 import changes
from .auto55 import distance
from .auto57 import read_design as previous
from .details import rgb
from .pilot57 import refine, crossed_palms
from .reference import subject, prepare
from .wardrobe import to_hex
from .fabric58 import band_pair, narrow_piping, pale_cuff, shoulder_trim

SIDES = ("left", "right")


def hints(a):
    desc = a["description"]
    return " ".join(
        _affirmative(t)
        for t in (desc["top"], desc["accessory"], a.get("focus", {}).get("detail", ""))
    )


def flat_cuff(d):
    d["rolled"] = False
    d["features"].pop("contrast_cuffs", None)
    for key in ("shirt", "cuffs"):
        d["accents"].pop(key, None)
    for key in ("lining", "watch"):
        d["finishing"].pop(key, None)


def adjust(d, a, lines, samples):
    notes = []
    words = hints(a)
    if (
        not lines
        and d["arm_length"] == "short"
        and not d["bare"]
        and "tank top" in words
        and not re.search(r"under|layer|jacket|coat|sleeve|hood", words)
    ):
        d["bare"] = True
        notes.append("tank")
    if len(lines) != 2 or len(samples) != 2 or min(p["valid"] for p in lines.values()) < 0.66:
        return notes
    cut = [p["edge"] for p in lines.values()]
    hands = d["handwear"]

    def least(key):
        return min(p[key] for p in lines.values())

    def most(key):
        return max(p[key] for p in lines.values())

    def both(key):
        return min(h["palm"][key] for h in samples.values())

    rolled = re.search(r"roll(?:ed)?[ -]?(?:up|sleeve)|folded (?:sleeves|cuff)", words)
    short = re.search(r"short[ -]?sleeve", words)
    if (
        d["rolled"]
        and short
        and not rolled
        and all(cut)
        and max(cut) <= 19
        and least("forearm") > 0.54
        and not d["glove"]
    ):
        flat_cuff(d)
        d["arm_length"] = "short"
        notes.append("short_hem")
    elif (
        d["rolled"]
        and not rolled
        and most("forearm") < 0.24
        and (
            d["glove"]
            and least("elbow_cloth") > 0.65
            and both("dark") > 0.77
            and "glove" in words
            or "vest" in words
            and not d["glove"]
            and all(
                all(p["light"] > 0.56 for p in h["arm"][4:8])
                and h["arm"][8]["ink"]
                and min(rgb(h["arm"][8]["ink"])) > 170
                for h in samples.values()
            )
        )
    ):
        flat_cuff(d)
        notes.append("covered_forearm")
    if (
        d["bare"]
        and short
        and "ruffl" in words
        and most("upper_skin") < 0.4
        and least("forearm") > 0.5
        and not d["finishing"].get("binding")
        and not d["finishing"].get("vest")
    ):
        d["bare"] = False
        notes.append("cap")
    # A pale fold ends *before* bare fingertips even when the wrist detector
    # lands on the light cloth. Color or a caption alone is insufficient.
    if (
        d["arm_length"] == "long"
        and "white cuff" in words
        and both("skin") > 0.50
        and max(h["palm"]["light"] for h in samples.values()) < 0.12
        and least("elbow_cloth") > 0.58
        and most("forearm") > 0.30
        and all(
            any(
                p["ink"] and min(rgb(p["ink"])) > 182 and np.ptp(rgb(p["ink"])) < 34
                for p in m["arm"][5:8]
            )
            for m in samples.values()
        )
    ):
        if d["glove"] and d["glove"] == "wrist" and not d["finishing"].get("short_pair"):
            for side, h in hands.items():
                if h["kind"] == "wrist":
                    h.update(kind=None, ink=None)
            d.update(glove=None, glove_ink=None)
            notes.append("palm")
        if not d["glove"]:
            d["rolled"] = True
            notes.append("turned_cuff")
    if (
        not d["rolled"]
        and not d["bare"]
        and d["glove"] != "long"
        and rolled
        and least("elbow_cloth") > 0.37
        and least("forearm") > 0.44
        and not any(d["finishing"].get(k) for k in ("cap", "binding"))
    ):
        d.update(rolled=True, arm_length="long")
        d["features"].pop("trim", None)
        d["accents"].pop("piping", None)
        notes.append("rolled")
    return notes


def combine(im, old, a, pose, info):
    revised, marks = refine(im, old, a, pose, info)
    if marks:
        d = deepcopy(revised)
    else:
        d = dict(
            base(extend(old)),
            version="5.7",
            **info["ends"],
            **{
                k: deepcopy(info[k])
                for k in (
                    "features",
                    "accents",
                    "handwear",
                    "sailor",
                    "compact",
                    "updo",
                    "finishing",
                )
            },
        )
    samples = a["local55"]["measurements"]
    notes = adjust(d, a, info["profiles"], samples)
    desc = a["description"]
    words = hints(a)
    hands = d["handwear"]
    if pose and desc["framing"] == "full":
        crop, mask = subject(im)
        if list(crop.size) != pose["size"]:
            raise ValueError("Pose and image sizes do not match")
        pixels = np.asarray(crop.convert("RGB"), float)
        arms = {s: np.asarray(pose["joints"][s], float)[:3, :2] for s in SIDES}
        if (
            d["bare"]
            and "white glove" in words
            and not d["finishing"].get("short_pair")
            and not any(v["kind"] == "band" for v in hands.values())
            and not marks.get("palms")
        ):
            pair = crossed_palms(pixels, mask, arms)
            if pair:
                for side, ink in pair.items():
                    hands[side].update(kind="wrist", ink=ink)
                d["accents"].pop("elbow_glove", None)
                d.update(glove="wrist", glove_ink=pair["left"])
                marks["palms"] = pair
        if d["bare"] and "wrist" in words and not d["glove"] and not marks.get("bands"):
            colors = band_pair(pixels, mask, arms, samples)
            if colors:
                for side, ink in colors.items():
                    hands[side].update(kind="band", ink=ink)
                marks["bands"] = colors
        if (
            d["bare"]
            and "tank" in words
            and not d["finishing"].get("binding")
            and not (d["tie"] or d["bow"] or d["high_collar"] or d["sailor"])
        ):
            trim = shoulder_trim(pixels, mask, arms, d)
            if trim:
                d["finishing"]["binding"] = trim
                notes.append("binding")
        if (
            d["legs"] != "pleats"
            and re.search("track|sweat|sport|stripe", desc["bottom"].lower())
            and narrow_piping(pixels, mask)
        ):
            marks["side_stripe"] = True
        if (
            d["arm_length"] == "short"
            and "glove" in words
            and not marks.get("palms")
            and not d["finishing"].get("short_pair")
            and not marks.get("opera")
        ):
            for side, hand in hands.items():
                if hand["kind"] != "wrist" or min(rgb(hand["ink"])) < 150:
                    continue
                ink = pale_cuff(pixels, mask, arms[side])
                if ink and distance(ink, hand["ink"]) < 50:
                    hand.update(kind="long", ink=ink)
                    d.update(glove="long", glove_ink=ink)
                    marks["opera"] = side
                    break
        if d["rolled"] and not d["finishing"].get("lining") and len(samples) == 2:
            # Compare both folded linings to the shirt and the exposed skin.
            cuffs = []
            for sample in samples.values():
                for cell in sample["arm"][4:6]:
                    v = cell.get("ink")
                    if (
                        v
                        and min(rgb(v)) > 122
                        and np.mean(rgb(v)) > np.mean(rgb(d["sleeve"])) + 20
                        and distance(v, d["sleeve"]) > 48
                        and distance(v, d["skin"]) > 28
                    ):
                        cuffs.append(v)
                        break
            if len(cuffs) == 2 and distance(*cuffs) < 30:
                marks["welt"] = to_hex(np.median([rgb(v) for v in cuffs], axis=0).astype(int))
        if (d["updo"] == "bun" or d["finishing"].get("topknot")) and "bun" in desc["hair"].lower():
            marks["chignon"] = True
    if marks.get("calf"):
        crop, mask = subject(im)
        leg = slice(int(crop.height * 0.76), int(crop.height * 0.89))
        colors = np.asarray(crop.convert("RGB"), float)[leg][np.asarray(mask)[leg] > 0]
        if not len(colors) or np.mean(np.linalg.norm(colors - rgb(d["skin"]), axis=1) < 40) < 0.34:
            marks.pop("calf")
    if d["legs"] == "pleats":
        marks.pop("side_stripe", None)
    ends = {k: d[k] for k in info["ends"]}
    meta = dict(
        info,
        ends=ends,
        handwear=hands,
        features=d["features"],
        accents=d["accents"],
        finishing=d["finishing"],
        updo=d["updo"],
        decisions=notes,
        tailoring=marks,
    )
    if not notes and not marks:
        return old, meta
    return dict(d, version="5.8", tailoring=marks), meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, info = combine(prepare(reference), old, a, a["pose55"], a["local57"])
    delta = changes(old, d)
    return d, dict(a, reader="5.8", local58=info, changes58=delta, since57=delta)
