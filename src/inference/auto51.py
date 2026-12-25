"""Reader 5.1. Keep the torso and arm length independent, even with gloves."""

import re

from src.inference.arms51 import measure
from src.inference.atelier48 import short
from src.inference.auto49 import changes, extend
from src.inference.auto50 import read_design as previous
from src.inference.reference import prepare


def decide(d, audit, ev, evidence, answers):
    desc = audit["description"]
    top = desc["top"].lower()
    if (
        not short(d)
        and re.search(r"\btank[ -]top\b", top)
        and not re.search("over|under|jacket|coat", top)
    ):
        return "short", "tank"
    scores = ev.get("scores", {})
    if not all(k in scores for k in ("torso", "left", "right")):
        return None, "unmeasured"
    views = [scores[k] for k in ("torso", "left", "right")]
    bare, little = ([v[k] - v["long"] for v in views] for k in ("bare", "short"))
    arms = [evidence.get(k, {}) for k in ("left", "right")]
    runs = [r.get("run", 0) for r in arms]
    high = [r.get("upper", 0) for r in arms]
    if short(d):
        # A guessed tee on an unreadable outfit with no visible skin.
        if (
            "unknown" in top
            and not re.search("[a-z]", top.replace("unknown", ""))
            and evidence.get("face")
            and not any(runs)
            and max(bare + little) < 0.010
        ):
            return "long", "unsupported"
        return None, "keep"
    if desc["framing"] == "portrait" or re.search(
        r"\b(?:blazer|coat|jacket|cloak|cape|gauntlets?)\b", top + " " + desc["accessory"].lower()
    ):
        return None, "layer"
    vote = answers.get("length") or audit.get("focus", {}).get("arms", "")
    exposed = vote.startswith("A")
    # Detached arm pieces can cover the wrist while the upper arms remain
    # bare. A strong three-view consensus can survive a missing face match.
    if min(bare) > 0.015 and (
        min(high) >= 2
        or (exposed and min(high) > 0)
        or (max(high) >= 2 and min(bare) > min(little))
        or min(bare) > 0.03
    ):
        return "short", "upper"
    if min(runs) >= 5 and min(high) >= 2 and min(bare) > 0 and bare[0] > 0.015:
        return "short", "continuous"
    if exposed and "unknown" not in top:
        if min(runs) >= 3 and (min(bare) > 0 or min(little) > 0):
            return "short", "elbows"
        if max(runs) >= 6 and max(little[1:]) > 0.015 and min(little) > -0.01:
            return "short", "diagonal"
        if (
            min(runs) >= 3
            and max(high) >= 2
            and little[0] > 0
            and re.search(r"\b(?:wristbands?|gloves?|bracelets?)\b", desc["accessory"], re.I)
        ):
            return "short", "wrist"
    return None, "keep"


def combine(image, prior, audit, ev, lens, answers):
    data = measure(image, prior, ev)
    length, reason = decide(prior, audit, ev, data, answers)
    hood = (
        prior["version"] == "4.1"
        and prior["top"] == "hoodie"
        and "hood" in audit["description"]["top"].lower()
        and prior["scarf"] == "none"
    )
    d = prior.copy()
    if length or hood or data.get("patch"):
        d = extend(prior)
        if length:
            d["arm_length"] = length
        if data.get("patch"):
            d.update(data["patch"])
    return d, dict(data, decision=reason, hood=hood)


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, detail = combine(
        prepare(reference), old, a, a["local46"], a["local48"], a["local49"]["answers"]
    )
    diff = changes(old, d)
    return d, dict(a, reader="5.1", local51=detail, changes51=diff, since50=diff)
