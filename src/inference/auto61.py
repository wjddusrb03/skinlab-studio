"""Read independent cloth and hand samples. Ignore garment colour behind an occluded palm."""
from copy import deepcopy
import re
import numpy as np

from .auto52 import changes
from .auto55 import distance
from .auto58 import hints, SIDES
from .auto60 import read_design as previous
from .details import rgb
from .neck57 import window
from .pilot58 import unpack
from .pilot59 import median, pair_color
from .pilot60 import refine, watch_side
from .reference import prepare, subject


def shirt(im, pose, d, samples, words):
    if not (d["top"] == "shirt" and d["tie"] and "shirt" in words and
            d["arm_length"] == "long" and not d["bow"]):
        return
    if re.search(r"\b(?:jacket|blazer|coat|vest|cardigan)\b", words):
        return
    pairs = [pair_color([m["arm"][i]["ink"] for m in samples.values()], 55) for i in range(4)]
    fabric = [p for p in pairs if p]
    if len(fabric) < 3:
        return
    color = median([rgb(v) for v in fabric])
    if distance(color, d["outer"]) < 65 or max(distance(color, p) for p in fabric) > 50:
        return
    patch = window(im, pose)
    if not patch:
        return
    art, valid = patch
    match = (np.linalg.norm(art - rgb(color), axis=2) < 48) & valid
    if min(match[42:, x:x+18].mean() for x in (14, 68)) < .56:
        return
    # A vertically continuous strip, not a single dark button or a shadow.
    mid = art[42:, 38:62]
    same = (np.linalg.norm(mid - rgb(d["outer"]), axis=2) < 42) & valid[42:, 38:62]
    if (same.sum(1) >= 4).mean() < .69:
        return
    neck = median(mid[same])
    d.update(outer=color, sleeve=color, tie=neck, inner=color)
    return "shirt_panels"


def pale_wrist(im, pose, side):
    # A white cuff above the wrist does not suffice. Sample along the palm direction.
    points = np.array(pose["joints"][side])
    if len(points) < 13 or points[2, 2] < .52:
        return False
    src, valid = subject(im)
    if list(src.size) != pose["size"]:
        raise ValueError("Incorrect hand coordinates")
    center = points[2,:2] * .42 + points[12,:2] * .58
    x, y = np.rint(center).astype(int)
    r = max(3, round(src.height * .019))
    box = np.s_[max(0,y-r):y+r, max(0,x-r):x+r]
    px = np.asarray(src.convert("RGB"), float)[box]
    light = (px.min(2) > 205) & (np.ptp(px, axis=2) < 24)
    return int((light & valid[box].astype(bool)).sum()) > .40 * r * r


def dark_cuffs(d, samples, marks):
    """Require bilateral colour changes and independent support beyond both wrists."""
    if (d["arm_length"] != "long" or d["rolled"] or d["glove"] or d["bare"]
        or any(h["kind"] for h in d["handwear"].values()) or d["finishing"].get("watch")):
        return
    palms = [s["palm"] for s in samples.values()]
    if any(p["n"] < 70 or not p["ink"] for p in palms):
        return
    wrist = pair_color([s["arm"][9]["ink"] for s in samples.values()], 35)
    tips = pair_color([p["ink"] for p in palms], 48)
    if not wrist or not tips or max(rgb(wrist)) > 120:
        return
    if (min(distance(wrist,d[k] or d["outer"]) for k in ("skin","sleeve","outer","cloth")) < 52
            or min(distance(p["ink"], d["skin"]) for p in palms) < 40):
        return
    if max(p["skin"] for p in palms) < .10 and max(rgb(tips)) < 158:
        color = tips
    elif (all(.25 < p["skin"] < .72 and p["dark"] > .18 for p in palms)
          and distance(wrist,tips) > 65):
        marks["open_tips"] = True
        color = wrist
    else:
        return
    d.update(glove="wrist", glove_ink=color)
    for hand in d["handwear"].values():
        hand.update(kind="wrist", ink=color)
    return "paired_cuffs"


def hands(im, pose, d, samples, profiles, words):
    if d["top"] != "shirt" or d["legs"] not in ("jeans", "pants") or len(profiles) != 2:
        return
    if any(d["details60"].get(k) for k in ("gloves", "workshirt", "dial", "watch")):
        return
    if d["finishing"].get("palms") or d["accents"].get("elbow_glove"):
        return
    palms = {k:v["palm"] for k,v in samples.items()}
    obscured = {k for k,p in palms.items() if p["ink"] and distance(p["ink"],d["cloth"]) < 31
                and p["skin"] < .12 and .34 < pose["joints"][k][2][1]/pose["size"][1] < .54}
    if not obscured:
        return
    if (len(obscured) == 2 and d["rolled"] and d["glove"] == "wrist" and
        all(p["forearm"] > .64 and p["wrist_skin"] > .36 for p in profiles.values())
        and "glove" not in words and not any(d["handwear"][k]["kind"] != "wrist" for k in SIDES)):
        d.update(glove=None, glove_ink=None)
        for h in d["handwear"].values():
            h.update(kind=None, ink=None)
        return "trouser_overlap"
    if (len(obscured) == 1 and not any(h["kind"] for h in d["handwear"].values())
            and not d["rolled"] and d["arm_length"] == "long" and min(rgb(d["sleeve"])) < 205):
        visible = next(k for k in SIDES if k not in obscured)
        p = palms[visible]
        if (p["light"] > .54 and p["skin"] < .09 and p["ink"] and np.ptp(rgb(p["ink"])) < 26
                and all(pale_wrist(im, pose, side) for side in SIDES)):
            d.update(glove="wrist", glove_ink="#E9E9EF")
            for h in d["handwear"].values():
                h.update(kind="wrist", ink=d["glove_ink"])
            return "white_wrists"


def combine(im, old, a, pose, info):
    revised, marks = refine(im, old, a, pose, info)
    if revised.get("version") in ("5.9", "6.0"):
        d = deepcopy(revised)
    else:
        d = dict(unpack(revised, info), couture=deepcopy(info["couture"]))
    d["version"] = "6.0"
    d.setdefault("details60", {})
    notes = []
    if pose and a["description"]["framing"] == "full":
        samples = a["local55"]["measurements"]
        words = hints(a)
        if len(samples) == 2 and all(s["reliable"] for s in samples.values()):
            notes = [n for n in (shirt(im, pose, d, samples, words),
                                hands(im, pose, d, samples, info["profiles"], words)) if n]
            if "trouser_overlap" not in notes:
                result = dark_cuffs(d, samples, marks)
                if result:
                    notes.append(result)
            if "trouser_overlap" in notes and "watch" in words:
                side = watch_side(im, pose)
                if side:
                    d["handwear"][side].update(kind="band", ink="#BE8B27")
                    d["accents"]["strap"] = side
                    marks["gold"] = side
            if "shirt_panels" in notes:
                marks["placket"] = True
        if d["wear"] == "specs" and not d["beard"] and (d["haircut"] == "bun" or marks.get("high")):
            marks["frame"] = "#304377" if re.search(r"blue (?:eye)?glasses", words) else "#372D3F"
        if marks.get("crop") and d["pockets"]:
            marks["flaps"] = True
        if marks.get("turnback") and d["tailoring"].get("welt") and distance(
                d["tailoring"]["welt"], marks["turnback"]) < 45:
            marks.pop("turnback")
    meta = dict(info, ends={k:d[k] for k in info["ends"]},
                **{k:d[k] for k in ("handwear", "sailor", "compact", "updo", "features",
                                      "accents", "finishing", "tailoring", "couture", "details60")},
                decisions=notes, details61=marks)
    if not notes and not marks:
        return old, meta
    return dict(d, version="6.1", details61=marks), meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, info = combine(prepare(reference), old, a, a["pose55"], a["local60"])
    delta = changes(old, d)
    return d, dict(a, reader="6.1", local61=info, changes61=delta, since60=delta)
