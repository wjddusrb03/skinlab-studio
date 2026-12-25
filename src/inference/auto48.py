"""Separate clothing construction from sleeve length, and cross-check glasses."""

import re

from src.inference.atelier48 import upgrade
from src.inference.auto42 import _affirmative, _yes, read_design as read42
from src.inference.auto47 import apply as previous, PROTECTED
from src.inference.lenses48 import observe as lenses
from src.inference.reference import prepare
from src.inference.regions46 import observe
from src.inference.wardrobe import hint, to_hex

SHIRT = re.compile(r"\b(?:shirt|blouse)\b")
SHORT = re.compile(r"\b(?:short[ -]sleeved?s?|sleeveless)\b")
ORNAMENT = re.compile(r"\b([a-z]+) (bow[ -]?tie|bow|ribbon)\b")
ELSEWHERE = re.compile(r"\b(?:hair|waist|belt|wrist|head|back|hat|sash|skirt)\b")


def _frames(d, focus, audit, lens):
    regions = lens.get("scores", {})
    eye = audit.get("regions", {}).get("eyes", {}).get("similarities", {})
    if not {"head", "eyes"} <= regions.keys() or not {"glasses", "bare"} <= eye.keys():
        return
    scores = [regions[k] for k in ("head", "eyes")]
    margins = [s["frames"] - s["eyes"] for s in scores]
    vote = focus.get("specs", "").strip()
    if d["wear"] == "specs" and re.match(r"no\b", vote, re.I):
        # Require weak evidence on all three views before suppressing a local reading.
        if eye["glasses"] - eye["bare"] < 0.005 and max(margins) < 0.02:
            d["wear"] = "none"
    elif d["wear"] == "none" and _yes(vote):
        if (
            min(margins) > 0
            and max(margins) > 0.03
            and all(s["frames"] > s["covered"] for s in scores)
        ):
            d["wear"] = "specs"


def _ribbon(d, text):
    if d["tie"] or d["high_collar"] or d["scarf"] != "none":
        return
    for match in ORNAMENT.finditer(text):
        ink = hint(match[1])
        if ink is None:
            continue
        clause = (
            re.split(r"[,.;]", text[: match.start()])[-1]
            + " "
            + re.split(r"[,.;]|\band\b", text[match.end() :])[0]
        )
        if ELSEWHERE.search(clause) or re.match(
            r"\s+(?:in|on|at)\s+(?!(?:(?:the|her|his) )?(?:neck|collar|chest))", text[match.end() :]
        ):
            continue
        if match[2] in ("bow", "ribbon") and not re.search(
            r"\b(?:shirt|blouse|neck|collar|chest)\b", clause
        ):
            continue
        d["bow"] = to_hex(ink)
        if d["top"] == "tee" and SHIRT.search(text):
            d["top"] = "shirt"
        return


def _length(d, top, text, focus, ev, m):
    scores = ev.get("scores", {})
    if not {"left", "right", "torso"} <= scores.keys():
        return

    def short_margin(part):
        s = scores[part]
        return max(s["short"], s["bare"]) - s["long"]

    sides = [short_margin(k) for k in ("left", "right")]
    torso = short_margin("torso")
    if SHORT.search(text):
        if (
            d["top"] in {"shirt", "knit"}
            and not PROTECTED.search(text)
            and re.match(r"^a\b", focus.get("arms", "").strip(), re.I)
            and torso > 0
            and min(sides) > -0.01
        ):
            d["arm_length"] = "short"
        return
    if d["arm_length"] != "short":
        return
    if re.search(r"\bhoodie\b", top) and max(sides) < 0:
        d.update(top="hoodie", arm_length="long")
    elif d["top"] == "shirt" and m.get("face") and max(sides + [torso]) < 0.012:
        arms = m["left"][1:5] + m["right"][1:5]
        if None not in arms and max(arms) < 0.025:
            d["arm_length"] = "long"


def combine(prev, audit, ev, m, lens):
    d = upgrade(prev)
    if d.get("version") != "4.8":
        return d
    focus = audit.get("focus", {})
    top = _affirmative(audit["description"]["top"])
    text = top + ", " + _affirmative(focus.get("detail", ""))
    _frames(d, focus, audit, lens)
    _ribbon(d, text)
    _length(d, top, text, focus, ev, m)
    return d


def changes(before, after):
    return {k: [v, after[k]] for k, v in upgrade(before).items() if after[k] != v}


def apply(image, base, audit, ev, lens):
    _, _, prev, m = previous(image, base, audit, ev)
    return prev, combine(prev, audit, ev, m, lens), m


def read_design(reference, reviewer):
    base, audit = read42(reference, reviewer)
    image = prepare(reference)
    ev = observe(image, base, audit, reviewer)
    lens = lenses(image, audit, reviewer)
    prev, d, m = apply(image, base, audit, ev, lens)
    audit.update(
        reader="4.8",
        local46=ev,
        local47=m,
        local48=lens,
        revisions=changes(base, d),
        changes48=changes(prev, d),
    )
    return d, audit
