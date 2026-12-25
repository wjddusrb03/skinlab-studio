"""Keep sleeves, glove length and collar shape independent."""

import re

from src.inference.auto42 import _affirmative
from src.inference.auto49 import extend
from src.inference.auto52 import changes, read_design as previous
from src.inference.contour53 import neckline
from src.inference.reference import prepare
from src.inference.wardrobe import hint, to_hex


def garment(d, a, arms, local):
    desc = a["description"]
    top = desc["top"].lower()
    detail = a.get("focus", {}).get("detail", "").lower()
    text = ", ".join(_affirmative(t) for t in [top, desc["accessory"], detail])
    upper = [arms.get(k, {}).get("upper", 0) for k in ["left", "right"]]
    run = [arms.get(k, {}).get("run", 0) for k in ["left", "right"]]
    scores = local.get("scores", {})
    rolled = d.get("cuff") == "rolled"
    glove = "long" if d.get("cuff") == "gloves" else None
    color = d.get("glove_ink")
    short = d["arm_length"] == "short"
    action = "retain"
    bare = False
    if scores and desc["framing"] == "full":

        def delta(label):
            return [scores[k][label] - scores[k]["long"] for k in ("outfit", "left", "right")]

        uncovered = delta("bare")
        little = delta("short")
        named = bool(re.search(r"\b(sleeveless|tank top|halter top)\b", top))
        layer = re.search(r"\b(jacket|blazer|coat|cape|cloak|cardigan)\b", text)
        if not rolled and not layer:
            if named and max(upper) >= 2 and min(uncovered) > 0:
                short = True
                action = "bare"
            elif (
                ("strapless" in top or "off-shoulder" in top)
                and "long sleeve" in detail
                and not glove
            ):
                short = False
                action = "off-shoulder"
            elif (
                min(run) >= 5
                and max(upper) >= 4
                and min(little) > 0
                and not re.search(r"long[ -]sleeve|kimono|robe|sweater", text)
            ):
                short = True
                action = "elbows"
            bare = short and (
                named
                and max(upper) >= 2
                or min(upper) >= 4
                and (glove == "long" or min(uncovered) > 0.012)
            )
        if not glove and re.search(r"\bgloves?\b", text):
            for match in re.finditer(
                r"\b([a-z]+)(?: (?:fingerless|leather|short|long|opera))? gloves?\b", text
            ):
                ink = hint(match[1])
                if ink is not None:
                    color = to_hex(ink)
                    glove = (
                        "long" if short and "long gloves" in text and min(upper) >= 2 else "wrist"
                    )
                    break
    return dict(
        rolled=rolled,
        glove=glove,
        glove_ink=color,
        bare=bare,
        arm_length="short" if short else "long",
    ), action


def haircut(d, a, hair):
    # A close-up caption may call the fringe a bob even when almost no
    # matching hair is present on either side below the ear line.
    text = a.get("focus", {}).get("cut", "").lower()
    style = a["description"]["hair"].lower()
    zones = hair.get("zones", [])
    if (
        d.get("haircut") == "bob"
        and d.get("fringe") == "bob"
        and not re.search(r"\b(long|bob|braid|ponytail)\b", style)
        and re.search(r"\b(short|spiky|cropped|swept)\b", text)
        and len(zones) == 3
        and zones[0] >= 50
        and zones[2] < 0.22 * zones[0]
        and not hair.get("cover")
    ):
        return dict(d, haircut="sweep", fringe="swept")
    return d


def combine(im, prior, a, ev, arms, local, hair):
    d = extend(prior)
    collar, compact, measure = neckline(im, d, a, ev, local)
    ends, reason = garment(collar, a, arms, local)
    new = haircut(collar, a, hair)
    info = dict(collar=measure, compact=compact, sleeves=reason, ends=ends, hair=new != collar)
    if (
        compact
        or ends["bare"]
        or ends["glove"] == "wrist"
        or (ends["glove"] == "long" and prior.get("cuff") != "gloves")
    ):
        out = new.copy()
        out.pop("cuff", None)
        return dict(out, version="5.3", compact=compact, **ends), info
    if ends["arm_length"] != d["arm_length"]:
        new = dict(new, arm_length=ends["arm_length"])
    return (prior.copy() if new == d else new), info


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, m = combine(
        prepare(reference),
        old,
        a,
        a["local46"],
        a["local51"],
        a["local52"],
        a["local50"].get("hair", {}),
    )
    diff = changes(old, d)
    return d, dict(a, reader="5.3", local53=m, changes53=diff, since52=diff)
