"""Fuse independent collar and forearm evidence with the 5.8 clothing pass."""

from copy import deepcopy
import re

import numpy as np

from .auto42 import _affirmative
from .auto52 import changes
from .auto58 import hints, read_design as previous
from .details import rgb
from .neck57 import window
from .pilot58 import refine, unpack
from .reference import prepare


def collar(im, pose, a, d, rec):
    focus = a.get("focus", {})
    acc = _affirmative(a["description"]["accessory"])
    detail = _affirmative(focus.get("detail", ""))
    if (
        d["tie"]
        or d["bow"]
        or d["high_collar"]
        or d["scarf"] != "none"
        or d["finishing"].get("binding")
        or d["accents"].get("piping")
        or not focus.get("tie", "").lower().startswith("yes")
        or re.search(r"choker|scarf|in (?:the )?hair|cravat|sash", acc + " " + detail)
    ):
        return
    if d["sailor"]:
        # The collar and long tie can be the same colour. Require a drop
        # below the knot as well as two explicit observations of a tie.
        tie = r"\b(?:neck[ -]?)?tie\b"
        if (
            d["top"] != "shirt"
            or not re.search(tie, acc)
            or not re.search(tie, detail)
            or re.search("bow|ribbon", acc + detail)
        ):
            return
        patch = window(im, pose)
        if patch is None:
            return
        art, valid = patch
        match = (np.linalg.norm(art - rgb(d["sailor"]), axis=2) < 62) & valid
        drop = match[48:, 39:61].sum(1)
        if (drop >= 3).sum() >= 23 and np.median(drop) < 17:
            d.update(tie=d["sailor"], sailor=None)
            d["features"].pop("kerchief", None)
            d["features"].pop("trim", None)
            return "tie_drop"
    elif d["top"] in ("tee", "shirt", "knit"):
        # Dark knots may not have enough chroma for the two-loop test.
        if "black bow tie" in acc and "bow tie" in detail and min(rgb(d["outer"])) > 170:
            d.update(bow="#302D39", compact=True)
            return "dark_knot"
        if (
            rec
            and re.search(r"\b(?:ribbon|bow tie)\b", acc)
            and "collar" in detail
            and rec["wings"]
            and 0.25 < rec["fill"] < 0.49
            and abs(rec["center"] - 34) <= 10
            and np.linalg.norm(np.subtract(rgb(rec["ink"]), rgb(d["skin"]))) > 75
            and np.linalg.norm(np.subtract(rgb(rec["ink"]), rgb(d["outer"]))) > 68
        ):
            d["bow"] = rec["ink"]
            return "wide_knot"


def sleeves(d, a, lines, marks):
    p = list(lines.values())
    if (
        not p
        or min(s["valid"] for s in p) < 0.70
        or d["bare"]
        or d["glove"]
        or d["rolled"]
        or marks.get("pocket")
        or any(v["kind"] for v in d["handwear"].values())
        or any(d["features"].get(k) for k in ("trim", "contrast_cuffs", "wrist"))
        or any(d["accents"].get(k) for k in ("cuffs", "shirt", "piping"))
        or d["finishing"].get("cap")
        or d["tailoring"].get("edging")
    ):
        return
    edge = [s["edge"] or 0 for s in p]
    words = hints(a)
    if d["arm_length"] == "short":
        if (
            len(p) == 2
            and min(edge) >= 20
            and not re.search("short[ -]?sleeve", words)
            and max(s["elbow_cloth"] for s in p) > 0.65
            and abs(edge[0] - edge[1]) <= 3
        ):
            d["arm_length"] = "long"
            return "past_elbow"
    elif a.get("focus", {}).get("arms", "").startswith("A"):
        clear = all(s["forearm"] > 0.72 and s["elbow_cloth"] < 0.15 for s in p)
        if clear and (len(p) == 2 or p[0]["upper_skin"] > 0.78):
            d["arm_length"] = "short"
            return "free_elbow"


def combine(im, old, a, pose, info):
    revised, marks = refine(im, old, a, pose, info)
    d = deepcopy(revised) if marks else unpack(old, info)
    decisions = []
    if a["description"]["framing"] == "full":
        neck = collar(im, pose, a, d, info["ribbon"])
        if neck == "tie_drop":
            marks["school"] = "edged" if info["features"].get("trim") else "plain"
        arm = sleeves(d, a, info["profiles"], marks)
        decisions.extend(v for v in (neck, arm) if v)
        hair = a["description"]["hair"].lower()
        if d["wear"] == "specs" and not d["beard"] and d["fringe"] == "classic":
            if re.search("curl|wavy|wave", hair):
                marks["spectacles"] = (
                    "wine"
                    if re.search(r"\bred (?:rim|frame|glasses|eyeglasses)", hints(a))
                    else "graphite"
                )
        if d["tailoring"].get("chignon") and "bun" in hair:
            marks["bun"] = True
    meta = dict(
        info,
        ends={k: d[k] for k in info["ends"]},
        **{
            k: d[k]
            for k in (
                "handwear",
                "sailor",
                "compact",
                "updo",
                "features",
                "accents",
                "finishing",
                "tailoring",
            )
        },
        decisions=decisions,
        couture=marks,
    )
    if not decisions and not marks:
        return old, meta
    return dict(d, version="5.9", couture=marks), meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, info = combine(prepare(reference), old, a, a["pose55"], a["local58"])
    delta = changes(old, d)
    return d, dict(a, reader="5.9", local59=info, changes59=delta, since58=delta)
