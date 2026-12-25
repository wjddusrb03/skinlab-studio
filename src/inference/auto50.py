"""Reader 5.0 refines the output of 4.9 without mutating its evidence or designs."""

import re

from src.inference.auto49 import read_design as previous, changes, extend
from src.inference.reference import prepare
from src.inference.tones50 import hair, tie_stroke
from src.inference.details import rgb


def band(audit, lens):
    tag = audit["description"]["headwear"] + " " + audit["description"]["accessory"]
    if not re.search(r"\b(blindfold|mask|eye band)\b", tag, re.I):
        return False
    scores = audit["regions"].get("eyes", {}).get("similarities", {})
    views = lens.get("scores", {})
    if not all(k in scores for k in ("blindfold", "glasses", "sunglasses", "bare")) or not all(
        k in views for k in ("head", "eyes")
    ):
        return False
    return scores["blindfold"] > max(
        scores["glasses"] + 0.009, scores["sunglasses"], scores["bare"] + 0.018
    ) and all(v["covered"] > max(v["frames"] + 0.003, v["eyes"] + 0.02) for v in views.values())


def combine(image, d49, audit, ev, lens, answers):
    d = d49.copy()
    sample = hair(image, audit, d)
    if sample.get("accept"):
        d["hair"] = sample["ink"]
    covered = d["wear"] in ("specs", "none") and band(audit, lens)
    if covered:
        d = extend(d)
        d.update(wear="band", band_ink="#17151F")
    neck = answers.get("neck", "").lower().split()
    stroke = {}
    if neck[:1] == ["a"] and d["scarf"] == "none" and not d.get("bow") and not d.get("high_collar"):
        stroke = tie_stroke(image, ev)
        if stroke and d.get("tie"):
            ink = rgb(d["tie"])
            if stroke["kind"] == "dark" and max(ink) < 130 and max(ink) - min(ink) > 30:
                d["tie"] = stroke["ink"]
        elif stroke and d["top"] in ("knit", "shirt", "jacket"):
            scores = ev["scores"]["neck"]
            if (
                stroke["kind"] == "silver"
                and any(c in neck for c in ("gray", "grey", "silver"))
                and scores["tie"] > max(scores["plain"], scores["bow"], scores["scarf"]) + 0.009
            ):
                d = extend(d)
                d.update(tie=stroke["ink"], top="shirt" if d["top"] == "knit" else d["top"])
    # Preserve visible hairstyle when a new accessory upgrades a legacy design.
    desc = audit["description"]
    if d49["version"] == "4.1" and d["version"] == "4.8":
        if "spik" in desc["hair"].lower():
            d["fringe"] = "spikes"
        elif d["haircut"] in ("waves", "bob") and re.search(
            r"\b(long|straight|bob)\b", desc["hair"], re.I
        ):
            d["fringe"] = "bob"
    if (
        d["top"] == "hoodie"
        and d.get("arm_length") == "short"
        and not d.get("bow")
        and re.search(r"\bt[ -]?shirt\b", desc["top"], re.I)
        and not re.search(r"hood|drawstring", desc["top"], re.I)
    ):
        d["top"] = "tee"
    return d, dict(hair=sample, blindfold=covered, stroke=stroke)


def read_design(reference, reviewer):
    prior, a = previous(reference, reviewer)
    d, detail = combine(
        prepare(reference), prior, a, a["local46"], a["local48"], a["local49"]["answers"]
    )
    diff = changes(prior, d)
    return d, dict(a, reader="5.0", local50=detail, changes50=diff, since49=diff)
