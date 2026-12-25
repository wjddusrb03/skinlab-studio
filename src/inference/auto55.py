"""Revise arm coverage only with consistent anatomical and colour evidence."""

import re
import numpy as np

from src.inference.auto42 import _affirmative
from src.inference.auto49 import extend
from src.inference.auto52 import changes
from src.inference.auto54 import finish, read_design as previous
from src.inference.atelier54 import base
from src.inference.details import rgb
from src.inference.pilot54 import refine
from src.inference.pose55 import detect
from src.inference.reference import prepare
from src.inference.sleeves55 import sample


def distance(a, b):
    return float(np.linalg.norm(np.subtract(rgb(a), rgb(b))))


def left_right(d, audit, measured):
    ends = finish(d)
    hands = {side: dict(kind=ends["glove"], ink=ends["glove_ink"]) for side in ("left", "right")}
    if not measured or audit["description"]["framing"] != "full":
        return ends, hands
    desc = audit["description"]
    top = desc["top"].lower()
    text = " ".join(
        _affirmative(s) for s in (top, desc["accessory"], audit.get("focus", {}).get("detail", ""))
    )
    glove_text = "glove" in text
    open_top = re.search(r"sleeveless|halter|tank top|off.shoulder|strapless", text)
    closed = re.search(r"jacket|coat|blazer|armou?r|robe|long.sleeve|hoodie|sweater", top)
    upper, folded, covered = [], [], {}
    for side, m in measured.items():
        if not m["reliable"]:
            continue
        arm = m["arm"]
        s = np.array([r["skin"] for r in arm])
        if min(s[:2]) > 0.43 or (s[:3].mean() > 0.38 and s[2:5].mean() > 0.55):
            upper.append(side)
        if s[2:5].max() < 0.33 and s[6:9].mean() > 0.50 and s[6:9].min() > 0.25:
            folded.append(side)
        if not m["knuckles"] or m["confidence"] < 0.30:
            continue
        palm = m["palm"]
        if palm["skin"] > 0.42 and palm["n"] >= 10:
            hands[side] = dict(kind=None, ink=None)
        if palm["skin"] > 0.12 or palm["n"] < 10:
            continue
        for ink in ("dark", "light"):
            if palm[ink] < (0.48 if ink == "dark" else 0.59):
                continue
            near = np.mean([r[ink] for r in arm[7:]])
            # Mitigate false positives on pockets, props, rolled white
            # sleeves and sleeves that swallow the entire hand.
            if ink == "light" and (near < 0.32 or distance(palm["ink"], d["skin"]) < 30):
                continue
            if near < 0.26 and not (glove_text or palm[ink] > 0.72 or palm["skin"] < 0.025):
                continue
            covered[side] = ink

    if (
        not closed
        and not ends["rolled"]
        and upper
        and (open_top or len(upper) == 2 and ends["arm_length"] == "short")
    ):
        ends.update(arm_length="short", bare=True)
    if (
        not ends["bare"]
        and ends["glove"] != "long"
        and folded
        and ("roll" in text or len(folded) == 2 and re.search(r"shirt|blouse|button", text))
    ):
        ends.update(rolled=True, arm_length="long")
    for side, m in measured.items():
        arm = m["arm"]
        palm = m["palm"]
        if side in covered:
            shade = covered[side]
            matched = list(covered.values()).count(shade) == 2
            if not (
                matched
                or glove_text
                or (
                    ends["bare"]
                    and palm[shade] > 0.6
                    and np.mean([r[shade] for r in arm[4:]]) > 0.70
                )
                or (
                    m["confidence"] > 0.7
                    and palm[shade] > 0.72
                    and (distance(palm["ink"], d["sleeve"]) > 48 or ends["arm_length"] == "short")
                )
            ):
                continue
            long = ends["arm_length"] == "short" and np.mean([r[shade] for r in arm[4:9]]) > 0.45
            ink = ends["glove_ink"]
            if not ink or distance(ink, palm["ink"]) > 95:
                ink = palm["ink"]
            hands[side] = dict(kind="long" if long else "wrist", ink=ink)
        elif (
            m["reliable"]
            and m["knuckles"]
            and m["confidence"] > 0.56
            and (ends["arm_length"] == "short" or ends["rolled"])
            and palm["skin"] > 0.42
            and max(r["skin"] for r in arm[4:7]) > 0.57
        ):
            wrist = max(arm[7:], key=lambda r: r["dark"])
            for r in arm[7:]:
                if r["ink"] and r["skin"] < 0.20:
                    red, green, blue = rgb(r["ink"])
                    if red > 155 and red > green > 90 and green - blue > 58:
                        hands[side] = dict(kind="band", ink=r["ink"])
                        break
            if wrist["dark"] > 0.55:
                hands[side] = dict(kind="wrist" if glove_text else "band", ink=wrist["ink"])
    kind = next((v for v in ("long", "wrist") if any(r["kind"] == v for r in hands.values())), None)
    ink = next((r["ink"] for r in hands.values() if r["kind"] == kind), None)
    ends.update(glove=kind, glove_ink=ink)
    return ends, hands


def combine(im, old, a, ev, meta54, pose):
    revised, features = refine(im, old, a, ev, meta54)
    d = extend(revised)
    measured = sample(im, pose, d) if a["description"]["framing"] == "full" else {}
    ends, hands = left_right(d, a, measured)
    if not ends["rolled"]:
        features.pop("contrast_cuffs", None)
    if ends["bare"]:
        features.pop("trim", None)
    compact = d.get("compact", False)
    info = dict(
        ends=ends,
        compact=compact,
        handwear=hands,
        features=features,
        measurements=measured,
        updo=d.get("updo"),
        sailor=d.get("sailor"),
    )
    if (
        not features
        and ends == finish(d)
        and d.get("updo") != "pony"
        and all(r == dict(kind=ends["glove"], ink=ends["glove_ink"]) for r in hands.values())
    ):
        return revised, info
    new = dict(
        base(d),
        version="5.5",
        handwear=hands,
        features=features,
        compact=compact,
        updo=d.get("updo"),
        sailor=d.get("sailor"),
        **ends,
    )
    return new, info


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    im = prepare(reference)
    pose = detect(im)
    new, info = combine(im, old, a, a["local46"], a["local54"], pose)
    diff = changes(old, new)
    return new, dict(a, reader="5.5", pose55=pose, local55=info, changes55=diff, since54=diff)
