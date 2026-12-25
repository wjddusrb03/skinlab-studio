"""Combine sleeve boundaries with finger visibility and the previous fabric study."""

from copy import deepcopy
import re
from src.inference.auto49 import extend
from src.inference.auto52 import changes
from src.inference.auto55 import distance, read_design as previous
from src.inference.atelier55 import base
from src.inference.auto42 import _affirmative
from src.inference.pilot55 import refine
from src.inference.reference import prepare
from src.inference.sleeves56 import trace


def decide(d, a, info, lines):
    ends = info["ends"].copy()
    hands = deepcopy(info["handwear"])
    notes = []
    if not lines:
        return ends, hands, notes
    desc = a["description"]
    top = desc["top"].lower()
    words = " ".join(
        _affirmative(s) for s in (top, desc["accessory"], a.get("focus", {}).get("detail", ""))
    )
    named = re.search(r"sleeveless|halter|off.shoulder|tank top|strapless", top)
    reliable = [v for v in lines.values() if v["valid"] > 0.72]
    arms = info["measurements"]
    if len(reliable) == 2:

        def least(k):
            return min(m[k] for m in reliable)

        def most(k):
            return max(m[k] for m in reliable)

        paired = all(v["edge"] is not None for v in reliable)
        long = (
            least("fabric") > 0.44
            and least("elbow_cloth") > 0.53
            and most("upper_cloth") > 0.59
            and most("forearm") < 0.23
            and most("upper_skin") < 0.12
        )
        if (
            long
            and ends["arm_length"] == "short"
            and not named
            and not ends["glove"]
            and not any(h["kind"] for h in hands.values())
        ):
            ends.update(bare=False, arm_length="long", rolled=False)
            notes.append("fabric_to_wrist")
        elif ends["arm_length"] == "short" and not ends["rolled"]:
            if (
                ends["bare"]
                and not named
                and (
                    least("upper_cloth") > 0.54
                    or paired
                    and 5 <= least("edge")
                    and most("edge") <= 16
                )
            ):
                ends.update(bare=False)
                notes.append("cap_edge")
            if (
                not ends["bare"]
                and named
                and most("upper_cloth") < 0.2
                and (most("upper_skin") > 0.34 or ends["glove"] and least("elbow_cloth") > 0.50)
            ):
                ends.update(bare=True)
                notes.append("exposed_shoulder")
        if not ends["bare"] and not ends["rolled"] and ends["glove"] != "long" and paired:
            fold = least("edge") >= 17 and most("edge") <= 27 and most("edge") - least("edge") <= 5
            if (
                fold
                and least("forearm") > 0.57
                and least("elbow_cloth") > 0.6
                and re.search(r"fold|roll|cuff|button.up", words)
            ):
                ends.update(rolled=True, arm_length="long")
                notes.append("matched_fold")
        if not ends["glove"] and not any(r["kind"] for r in hands.values()):
            palms = [m["palm"] for m in arms.values()]
            if (
                all(m["knuckles"] and m["confidence"] > 0.43 for m in arms.values())
                and all(
                    p["light"] > 0.56
                    and p["skin"] < 0.21
                    and p["ink"]
                    and distance(p["ink"], d["skin"]) > 24
                    for p in palms
                )
                and distance(palms[0]["ink"], palms[1]["ink"]) < 25
                and ("cuff" in words or "glove" in words)
            ):
                for side, m in arms.items():
                    hands[side] = dict(kind="wrist", ink=m["palm"]["ink"])
                notes.append("white_fingers")
    for side, other in (("left", "right"), ("right", "left")):
        m = arms[side]
        opposite = arms[other]
        line = lines.get(side, {})
        palm = m["palm"]
        if (
            hands[side]["kind"] == "wrist"
            and not hands[other]["kind"]
            and not line.get("hand")
            and opposite["palm"]["skin"] > 0.55
            and line.get("end_cloth", 0) > 0.65
            and palm["ink"]
            and distance(palm["ink"], d["sleeve"]) < 42
            and "glove" not in _affirmative(desc["accessory"])
            and ends["arm_length"] == "long"
        ):
            hands[side] = dict(kind=None, ink=None)
            notes.append("hidden_" + side)
    glove = next((h for k in ("long", "wrist") for h in hands.values() if h["kind"] == k), {})
    ends.update(glove=glove.get("kind"), glove_ink=glove.get("ink"))
    return ends, hands, notes


def combine(im, old, a, pose, info):
    revised, accents = refine(im, old, a, pose, info)
    d = extend(revised)
    lines = trace(im, d, pose, info)
    if a["description"]["framing"] == "full":
        shoes = a["description"].get("shoes", "").lower()
        if d.get("footwear") == "boots" and re.search(r"lace[ -]?up|laces", shoes):
            accents["laces"] = True
        if d.get("top") == "jacket" and d.get("tie") and not d.get("scarf") in {"left", "right"}:
            accents["lapel"] = True
        if (
            d.get("top") == "shirt"
            and d.get("tie")
            and not d.get("double_buttons")
            and not d.get("high_collar")
        ):
            accents["collar"] = True
        if (
            d.get("top") == "hoodie"
            and "drawstring" in a.get("focus", {}).get("detail", "").lower()
        ):
            accents["pouch"] = True
    measured = dict(info)
    if accents and d.get("handwear"):
        hands = d["handwear"]
        measured.update(
            handwear=hands, ends=dict(info["ends"], glove=d["glove"], glove_ink=d["glove_ink"])
        )
    ends, hands, notes = decide(d, a, measured, lines)
    features = dict(d.get("features", {}))
    if ends["arm_length"] != "short" or ends["bare"]:
        features.pop("trim", None)
        accents.pop("piping", None)
    meta = dict(
        ends=ends,
        handwear=hands,
        compact=info["compact"],
        updo=info["updo"],
        sailor=info["sailor"],
        profiles=lines,
        decisions=notes,
        accents=accents,
        features=features,
    )
    if not accents and not notes:
        return old, meta
    new = dict(
        base(d),
        version="5.6",
        compact=meta["compact"],
        sailor=meta["sailor"],
        updo=meta["updo"],
        handwear=hands,
        features=features,
        accents=accents,
        **ends,
    )
    return new, meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    new, info = combine(prepare(reference), old, a, a["pose55"], a["local55"])
    diff = changes(old, new)
    return new, dict(a, reader="5.6", local56=info, changes56=diff, since55=diff)
