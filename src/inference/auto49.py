"""Independent upper-body decisions with editable 4.8 output and evidence."""

import re

from src.inference.auto42 import read_design as read42, _affirmative
from src.inference.auto48 import apply as previous, _ribbon, SHORT
from src.inference.atelier48 import upgrade
from src.inference.details import rgb
from src.inference.lenses48 import observe as lenses
from src.inference.pigments49 import gap, pigments
from src.inference.reference import prepare, visible
from src.inference.regions46 import observe as regions
from src.inference.upper49 import observe as upper_body
from src.inference.visible49 import details, vote
from src.inference.wardrobe import hint, to_hex

LONG = re.compile(r"\b(?:long[ -]sleeve[ds]?|wrist[- ]length|overcoat|rolled|cloak|trench|cape)\b")
FORMAL = re.compile(r"\b(?:necktie|tie|shirt|suit|blouse|uniform|jacket|vest|blazer)\b")


def extend(d):
    if d.get("version") != "4.1":
        return upgrade(d)
    return upgrade(
        dict(
            d,
            version="4.2",
            fringe="classic",
            tie=None,
            high_collar=False,
            long_skirt=False,
            double_buttons=False,
            badge="none",
            badge_ink=None,
            hood_ink=None,
            band_ink=None,
            pockets=False,
        )
    )


def changes(before, after):
    a, b = extend(before), extend(after)
    return {k: [v, b[k]] for k, v in a.items() if v != b[k]}


def palette(d, swatches, text):
    old = rgb(d["outer"])
    if not swatches:
        return None
    lead = swatches[0]
    color = rgb(lead["ink"])
    left, center, right = lead["bands"]
    # Require a distributed swatch, rather than just a central patch or open lapel.
    major = (
        lead["share"] > 0.40 and min(left, right) > 0.20 and center > 0.21 and lead["levels"] >= 4
    )
    vest = bool(re.search(r"\b(?:vest|waistcoat|sleeveless sweater)\b", text))
    if major and gap(color, old) > 110:
        dark = max(color) < 115 and min(old) > 180
        lining = gap(color, rgb(d["inner"])) < 26
        if (dark and re.search(r"\b(?:black|dark|navy)\b", text)) or (lining and vest):
            if d["sleeve"] == d["outer"] and not vest:
                d["sleeve"] = lead["ink"]
            d["outer"], d["inner"] = lead["ink"], d["outer"]
    # A secondary swatch must recur at multiple heights. Exclude neckwear
    # and shadows with a very similar hue.
    for swatch in swatches:
        ink = rgb(swatch["ink"])
        if swatch["share"] < 0.12 or swatch["levels"] < 3 or gap(ink, rgb(d["outer"])) < 80:
            continue
        if any(d.get(k) and gap(ink, rgb(d[k])) < 42 for k in ("bow", "tie", "skin", "hair")):
            continue
        left, mid, right = swatch["bands"]
        if max(left, right) < 0.14 or min(left, right) < 0.04:
            continue
        if (
            mid > 0.32
            and mid > max(left, right) + 0.16
            and re.search(r"\b(?:lining|inner shirt|shirt underneath)\b", text)
        ):
            d["inner"] = swatch["ink"]
        elif (
            min(left, right) > 0.31
            and mid < 0.16
            and vest
            and re.search(r"\b(?:shirt|blouse)\b", text)
        ):
            d["sleeve"] = swatch["ink"]
        return swatch["ink"]
    return None


def neckwear(d, text, answer, ev, upper):
    if d["scarf"] != "none" or d["tie"] or d["bow"] or d["high_collar"]:
        return
    _ribbon(d, text)
    if d["bow"]:
        return
    decision = vote(answer)
    ink = hint(answer)
    if ink is None:
        return
    if decision == "B" and not re.search(r"\b(?:scarf|kerchief|necklace)\b", text):
        s = ev["scores"]["neck"]
        if (
            re.search(r"\b(?:bow|ribbon|bowtie)\b", text)
            or s["bow"] > max(s["tie"], s["plain"]) + 0.01
        ):
            d["bow"] = to_hex(ink)
    elif (
        decision == "A"
        and FORMAL.search(text)
        and not re.search(r"\b(?:scarf|bow|ribbon|cravat|bolo)\b", text)
    ):
        collar = upper["scores"]["collar"]
        if re.search(r"\b(?:tie|necktie)\b", text) or collar["tie"] > max(
            collar["bow"], collar["other"]
        ):
            d["tie"] = to_hex(ink)
            if d["top"] in ("tee", "knit"):
                d["top"] = "shirt"


def sleeves(d, text, ev, m, upper, answers, focus):
    def margin(key):
        s = ev["scores"][key]
        return max(s["short"], s["bare"]) - s["long"]

    left, body, right = map(margin, ("left", "torso", "right"))
    spans = [max((v or 0) for v in ev[side][1:3]) for side in ("left", "right")]
    if m.get("face"):
        spans = [
            max(s, *(v or 0 for v in m[side][1:4])) for s, side in zip(spans, ("left", "right"))
        ]
    exposed = max(spans) > 0.2
    if upper:
        value = vote(answers.get("length", ""))
        shoulder = upper["scores"]["shoulders"]
        contrast = shoulder["open"] - shoulder["covered"]
        if value == "C":
            return "estimated"
        if value == "B" and not SHORT.search(text) and contrast < 0:
            d["arm_length"] = "long"
            return "covered"
        if (
            value == "A"
            and not LONG.search(text)
            and (
                SHORT.search(text)
                or (
                    contrast > -0.025
                    and (
                        exposed
                        or body > 0
                        or "dress" in text
                        or (contrast > -0.01 and shoulder["open"] > shoulder["hidden"] - 0.03)
                    )
                )
            )
        ):
            d["arm_length"] = "short"
            return "open"
        return "estimated"
    if (
        d["arm_length"] == "long"
        and not LONG.search(text)
        and re.match(r"^a\b", focus.get("arms", ""), re.I)
    ):
        if exposed and (
            (min(left, right) > 0.008 and body > 0.012)
            or (min(left, right) >= 0 and max(left, right) > 0.01 and body > -0.005)
        ):
            d["arm_length"] = "short"
            return "open"
    return "baseline"


def measure(im, d, a, ev, m, reviewer, runtime=None):
    upper = upper_body(im, a, ev, reviewer)
    return dict(upper=upper, answers=details(im, upper, runtime), dyes=pigments(im, d, ev, m))


def combine(prev, a, ev, m, measured):
    info = a["description"]
    result = dict(length="estimated", secondary=None, lower_estimated=info["framing"] != "full")
    if not ev or not visible(info["top"]) or info["framing"] == "portrait":
        return prev.copy(), result
    d = extend(prev)
    focus = a.get("focus", {})
    cloth = ", ".join(_affirmative(k) for k in [info["top"], focus.get("detail", "")])
    upper, answers = measured["upper"], measured["answers"]
    if upper:
        neckwear(
            d,
            cloth + ", " + _affirmative(info.get("accessory", "")),
            answers.get("neck", ""),
            ev,
            upper,
        )
    result["length"] = sleeves(d, cloth, ev, m, upper, answers, focus)
    result["secondary"] = palette(d, measured["dyes"], cloth)
    if prev["version"] == "4.1" and not changes(prev, d):
        return prev.copy(), result
    return d, result


def apply(im, b, a, ev, lens, reviewer, runtime=None):
    d47, d48, m = previous(im, b, a, ev, lens)
    measured = measure(im, d48, a, ev, m, reviewer, runtime)
    d, result = combine(d48, a, ev, m, measured)
    return d47, d48, d, m, measured, result


def read_design(reference, reviewer):
    base, a = read42(reference, reviewer)
    im = prepare(reference)
    ev = regions(im, base, a, reviewer)
    lens = lenses(im, a, reviewer)
    d47, d48, d, m, measured, result = apply(im, base, a, ev, lens, reviewer)
    a.update(
        reader="4.9",
        local46=ev,
        local47=m,
        local48=lens,
        local49=measured,
        visible49=result,
        revisions=changes(base, d),
        changes49=changes(d47, d),
        since48=changes(d48, d),
    )
    return d, a
