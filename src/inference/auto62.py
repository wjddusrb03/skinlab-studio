"""Read the two sides of a cuff independently. Abstain on occluded boundaries."""
from copy import deepcopy
from .auto52 import changes
from .auto55 import distance
from .auto58 import hints, SIDES
from .auto61 import read_design as previous
from .atelier61 import base
from .pilot59 import median
from .pilot61 import refine, layers, watch_side, pale_wrist
from .details import rgb
from .reference import prepare


def continuity(s, p, d):
    """Use a local fabric reference. A plaid or shaded sleeve can differ from the torso."""
    ink = [a["ink"] for a in s["arm"]]
    if not s["reliable"] or len(ink) < 10 or not all(ink[:3]+ink[5:9]):
        return False
    ref = median([rgb(x) for x in ink[:3]])
    if (distance(ref,d["sleeve"]) > 58 or distance(ref,d["skin"]) < 43
            or p["end_cloth"] < .28 or p["elbow_cloth"] < .38):
        return False
    votes = [distance(x,ref) < 46 and distance(x,ref)+12 < distance(x,d["skin"])
             for x in ink[5:10] if x]
    return sum(votes) >= 3 and any(votes[2:]) and p["forearm"] < .52


def turn(s, p, d):
    """A folded cuff still covers the elbow, with a transition a little below it."""
    row = [x["ink"] for x in s["arm"]]
    if not s["reliable"] or len(row) < 10 or not all(row[2:9]):
        return False
    if (p["elbow_cloth"] < .70 or p["end_cloth"] > .20 or p["forearm"] < .60
            or p["wrist_skin"] < .46 or p["upper_skin"] > .14):
        return False
    cloth = median([rgb(c) for c in row[2:5]])
    return (distance(cloth,d["sleeve"]) < 38 and distance(cloth,d["skin"]) > 30
            and max(distance(x,cloth) for x in row[2:5]) < 24
            and all(distance(x,d["skin"])+10 < distance(x,cloth) for x in row[6:9]))


def shadow(d, samples, profiles, words):
    """Require an untracked hand plus two readings of clothing, with no glove boundary."""
    if (d["glove"] != "wrist" or d["rolled"] or "glove" in words
            or d["top"] not in ("jacket","coat","field","hoodie","zip")
            or all(p["hand"] for p in profiles.values())):
        return False
    for side in SIDES:
        s = samples[side]
        palm = s["palm"]["ink"]
        end = s["arm"][-1]["ink"]
        if (not s["reliable"] or not palm or not end or d["handwear"][side]["kind"]!="wrist"
                or distance(palm,end) > 36 or max(rgb(palm)) > 104
                or min(distance(palm,d["sleeve"]),distance(palm,d["cloth"])) > 40):
            return False
    return True


def boundary(d, samples, profiles, words, marks):
    if set(profiles)!=set(SIDES) or set(samples)!=set(SIDES):
        return
    if d["arm_length"]!="long" or d["bare"]:
        return
    if shadow(d,samples,profiles,words):
        d.update(glove=None,glove_ink=None)
        for h in d["handwear"].values():
            h.update(kind=None,ink=None)
        marks["shadow"]=True
    if (not d["rolled"] or "rolled" in words or marks.get("straps")
            or not all(continuity(samples[k],profiles[k],d) for k in SIDES)):
        return
    d["rolled"]=False
    d["features"].pop("contrast_cuffs",None)
    marks["length"]=True


def combine(im, old, a, pose, info):
    revised, marks = refine(im, old, a, pose, info)
    d = layers(revised, info)
    if pose and a["description"]["framing"] == "full":
        samples, profiles = a["local55"]["measurements"], info["profiles"]
        # A proposed length must not invalidate a band, an existing trim or workwear.
        trial, details = deepcopy(d), marks.copy()
        words = hints(a)
        boundary(trial,samples,profiles,words,details)
        if (len(profiles)==1 and d["arm_length"]=="short" and not d["bare"]
                and not d["glove"] and d["top"]=="shirt" and not d["sailor"]
                and "short sleeve" not in words and "short-sleeve" not in words):
            k = next(iter(profiles))
            if k in samples and turn(samples[k],profiles[k],d):
                trial.update(rolled=True, arm_length="long")
                details["fold"]=True
        if details != marks:
            try:
                base(trial)
            except ValueError:
                pass  # Keep the previously validated design when a downstream layer conflicts.
            else:
                d,marks = trial,details
    notes = list(marks)
    meta = dict(info, ends={k:d[k] for k in info["ends"]},
                **{k:d[k] for k in ("handwear", "sailor", "compact", "updo", "features",
                                      "accents", "finishing", "tailoring", "couture", "details60", "details61")},
                decisions=notes, details62=marks)
    if not notes and not marks:
        return old, meta
    return dict(d, version="6.2", details62=marks), meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, info = combine(prepare(reference), old, a, a["pose55"], a["local61"])
    delta = changes(old, d)
    return d, dict(a, reader="6.2", local62=info, changes62=delta, since61=delta)
