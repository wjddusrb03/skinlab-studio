"""Combine shoulder-relative bows, hand occlusion, hair length and sleeve contrast."""

import re
from copy import deepcopy
import numpy as np
from src.inference.atelier56 import base
from src.inference.auto42 import _affirmative
from src.inference.auto49 import extend
from src.inference.auto52 import changes
from src.inference.auto55 import distance
from src.inference.auto56 import read_design as previous
from src.inference.details import rgb
from src.inference.neck57 import inspect
from src.inference.pilot56 import refine
from src.inference.reference import prepare, subject


def arm_rules(d, a, profiles, arms):
    notes = []
    if not (len(profiles) == len(arms) == 2 and min(p["valid"] for p in profiles.values()) > 0.75):
        return notes
    desc = a["description"]
    words = " ".join(
        _affirmative(t)
        for t in [desc["top"], desc["accessory"], a.get("focus", {}).get("detail", "")]
    )

    def least(k):
        return min(p[k] for p in profiles.values())

    def most(k):
        return max(p[k] for p in profiles.values())

    if (
        d["bare"]
        and most("upper_skin") < 0.13
        and (most("elbow_cloth") > 0.66 or least("upper_cloth") > 0.5)
        and re.search(r"sleeve (?:patch|trim|stripe)|cap sleeves?|short.sleeve", words)
    ):
        d["bare"] = False
        notes.append("covered_cap")
    if (
        d["rolled"]
        and least("fabric") > 0.69
        and least("end_cloth") > 0.67
        and most("forearm") < 0.09
        and not d["glove"]
        and not any(h["kind"] for h in d["handwear"].values())
        and "roll" not in words
    ):
        d["rolled"] = False
        d["features"].pop("contrast_cuffs", None)
        d["accents"].pop("cuffs", None)
        d["accents"].pop("shirt", None)
        notes.append("closed_cuff")
    if d["arm_length"] == "short" and not d["glove"] and not d["rolled"]:
        # Look for a long undershirt visible beneath a contrasting sleeveless layer.
        if (
            "vest" in words
            and most("forearm") < 0.35
            and all(
                min(s["light"] for s in m["arm"][2:7]) > 0.64 and m["palm"]["skin"] > 0.47
                for m in arms.values()
            )
        ):
            d.update(rolled=True, arm_length="long", bare=False)
            d["features"].pop("trim", None)
            d["accents"].pop("piping", None)
            notes.append("underlayer")
    for side, other in (("left", "right"), ("right", "left")):
        h = d["handwear"][side]
        palm = arms[side]["palm"]
        if (
            h["kind"] == "wrist"
            and d["arm_length"] == "long"
            and not d["handwear"][other]["kind"]
            and arms[other]["palm"]["skin"] > 0.62
            and least("fabric") > 0.52
            and palm["skin"] > 0.15
            and palm["ink"]
            and distance(palm["ink"], h["ink"]) > 62
            and arms[side]["confidence"] < 0.72
            and not re.search(r"one glove|single glove|left glove|right glove|glove on", words)
        ):
            h.update(kind=None, ink=None)
            d.update(glove=None, glove_ink=None)
            notes.append("obscured_palm")
    return notes


def short_hair(im, pose, d, a):
    if (
        d["haircut"] != "waves"
        or d["fringe"] != "classic"
        or d["wear"] not in ("none", "specs")
        or d["beard"]
        or not pose
    ):
        return False
    style = a["description"]["hair"].lower()
    words = style + " " + a.get("focus", {}).get("cut", "").lower()
    if re.search(r"long|bob|braid|ponytail|shoulder", words) or not re.search(
        r"short|cropped|above the ear", words
    ):
        return False
    shoulders = np.array([pose["joints"][k][0] for k in ("left", "right")])
    x, y = shoulders.mean(0)[:2]
    span = abs(shoulders[0, 0] - shoulders[1, 0])
    if span < 22 or min(shoulders[:, 2]) < 0.60:
        return False
    crop, mask = subject(im)
    yy, xx = np.ogrid[: crop.height, : crop.width]
    region = mask & (np.abs(yy - y) < 0.15 * span) & (np.abs(xx - x) < 0.32 * span)
    pixels = np.asarray(crop.convert("RGB"), float)[region]
    return bool(
        len(pixels) > 40 and np.mean(np.linalg.norm(pixels - rgb(d["hair"]), axis=1) < 48) < 0.055
    )


def combine(im, old, a, pose, info):
    # Preserve the prior schema, including its colour samples, when no rule applies.
    revised, work = refine(im, old, a, pose, info)
    foundation = base(extend(revised))
    hand = deepcopy(revised.get("handwear", info["handwear"]))
    ends = {k: revised.get(k, v) for k, v in info["ends"].items()}
    d = dict(
        foundation,
        version="5.6",
        handwear=hand,
        accents=dict(revised.get("accents", {})),
        **ends,
        **{k: deepcopy(revised.get(k, info[k])) for k in ("features", "updo", "compact", "sailor")},
    )
    notes = arm_rules(d, a, info["profiles"], a["local55"]["measurements"])
    ribbon = inspect(im, pose, d, a)
    if (
        ribbon.get("accept")
        and not any(k in work for k in ("binding", "lining", "vest"))
        and not any(k in d["accents"] for k in ("piping", "shirt"))
    ):
        d.update(tie=None, bow=ribbon["ink"])
        for name in ("collar", "lapel"):
            d["accents"].pop(name, None)
        notes.append("bow_from_tie" if ribbon["replace"] else "bow")
    if short_hair(im, pose, d, a):
        d["fringe"] = "swept"
        notes.append("cropped_hair")
    if a["description"]["framing"] == "full":
        if d["fringe"] == "spikes" and d["wear"] == "band":
            work["tufts"] = True
        if d["fringe"] == "knot" and d["haircut"] == "bun" and not d.get("updo"):
            work["topknot"] = True
        if (
            d["haircut"] == "waves"
            and d["wear"] == "specs"
            and d["fringe"] == "classic"
            and not re.search(
                r"\blong\b|bob|braid",
                (a["description"]["hair"] + " " + a.get("focus", {}).get("cut", "")).lower(),
            )
        ):
            work["waves"] = True
    if old.get("fringe") != d["fringe"] and work:
        notes.append("hair_outline")
    meta = dict(
        info,
        ends={k: d[k] for k in ends},
        handwear=d["handwear"],
        features=d["features"],
        accents=d["accents"],
        updo=d["updo"],
        ribbon=ribbon,
        finishing=work,
        decisions=notes,
    )
    if not notes and not work:
        return old, meta
    return dict(d, version="5.7", finishing=work), meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    new, info = combine(prepare(reference), old, a, a["pose55"], a["local56"])
    delta = changes(old, new)
    return new, dict(a, reader="5.7", local57=info, changes57=delta, since56=delta)
