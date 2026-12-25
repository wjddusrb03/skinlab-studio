"""Independent decisions for a collar accessory and the ends of sleeves."""

import re
from src.inference.auto51 import read_design as previous
from src.inference.auto49 import extend
from src.inference.auto42 import _affirmative
from src.inference.atelier48 import short
from src.inference.cuffs52 import observe
from src.inference.neck52 import apply as neckline
from src.inference.wardrobe import hint, to_hex
from src.inference.reference import prepare


def changes(before, after):
    a, b = extend(before), extend(after)
    return {k: [a.get(k), b.get(k)] for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}


def sleeves(prior, audit, arms, local):
    d = prior.copy()
    desc = audit["description"]
    top = desc["top"].lower()
    text = ", ".join(
        _affirmative(s) for s in (top, desc["accessory"], audit.get("focus", {}).get("detail", ""))
    )
    scores = local.get("scores", {})
    if not scores or desc["framing"] != "full":
        return d, "limited"

    def delta(key):
        return [scores[k][key] - scores[k]["long"] for k in ("outfit", "left", "right")]

    bare, little, rolled, gloves = map(delta, ("bare", "short", "rolled", "gloves"))
    runs = [arms.get(k, {}).get("run", 0) for k in ("left", "right")]
    high = [arms.get(k, {}).get("upper", 0) for k in ("left", "right")]
    explicit = bool(
        re.search(r"\b(sleeveless|tank top|off.shoulder|bare shoulders|bikini|t.shirt)\b", top)
    )
    roll = bool(re.search(r"\b(rolled|pushed up|folded cuffs)\b", text))
    garment = bool(re.search(r"\b(shirt|blouse|button.down)\b", top)) and not explicit
    if garment and (
        roll
        or (
            rolled[0] > 0.008
            and min(rolled[1:]) > -0.012
            and max(bare) < 0
            and min(high) < 2
            and min(runs) <= 3
            and max(runs) >= 2
            and little[0] < 0.025
            and not re.search(r"\bshort.sleeve", top)
        )
    ):
        return dict(
            extend(d), version="5.2", arm_length="long", cuff="rolled", glove_ink=None
        ), "rolled"
    if short(d) and arms.get("face") and not any(runs) and not explicit:
        # Both arms covered in the measured region. Do not rely solely on
        # a short-sleeved caption when the sleeve reaches into long armwear.
        covered = min(gloves) > 0.014 and min(bare[1:]) < 0 and max(little) < 0.02
        draped = bool(re.search(r"\b(kimono|robe|cloak|cape|coat)\b", top)) and max(bare) < 0
        if covered or draped:
            return dict(extend(d), arm_length="long"), "covered"
    glove = re.search(r"\b(?:(\w+) )?(?:(?:elbow.length|long|opera) )?gloves\b", text)
    if (
        glove
        and min(high) >= 2
        and (
            explicit
            or re.search(r"\b(?:long|opera|elbow.length) gloves", text)
            or (min(gloves) > 0 and max(bare) > 0.01)
        )
    ):
        ink = hint(glove[1] or "") or hint(desc["accessory"])
        if ink:
            return dict(
                extend(d), version="5.2", cuff="gloves", glove_ink=to_hex(ink), arm_length="short"
            ), "gloves"
    # For short sleeves ending in separate arm covers, the shoulder
    # evidence and two arm crops can contradict the broad garment name.
    if not short(d) and min(gloves[1:]) > 0.013 and gloves[0] > 0 and arms.get("face"):
        focus = audit.get("focus", {}).get("arms", "").startswith("A")
        if max(high) >= 2 and focus and min(runs) < 2 and not re.search("coat|cloak|cape", top):
            return dict(extend(d), arm_length="short"), "separate"
        if (
            min(runs) >= 2
            and re.search(r"\b(puff\w*|ruffles?|frill\w*)\b", text)
            and min(bare) > -0.02
        ):
            return dict(extend(d), arm_length="short"), "puff"
    return d, "keep"


def combine(image, d51, audit, ev, arms, local):
    collar, detail = neckline(image, d51, audit, ev, local)
    d, action = sleeves(collar, audit, arms, local)
    return d, dict(collar=detail, sleeves=action)


def read_design(reference, reviewer):
    prior, a = previous(reference, reviewer)
    im = prepare(reference)
    local = observe(im, a["local46"], reviewer)
    d, m = combine(im, prior, a, a["local46"], a["local51"], local)
    diff = changes(prior, d)
    return d, dict(a, reader="5.2", local52=dict(local, **m), changes52=diff, since51=diff)
