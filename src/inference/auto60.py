"""Read neckwear by location and stripe continuity, preserving 5.9 evidence."""
from copy import deepcopy
import re
import numpy as np

from .auto42 import _affirmative
from .auto52 import changes
from .auto58 import hints
from .auto59 import read_design as previous
from .details import rgb
from .neck52 import captions
from .neck57 import window
from .pilot58 import unpack
from .pilot59 import refine
from .reference import prepare
from .wardrobe import to_hex


def strand(art, valid, ink):
    """A single tapered stripe below the knot, or a long uninterrupted drop."""
    mask = (np.linalg.norm(art - rgb(ink), axis=2) < 56) & valid
    # A windblown tie can leave the center strip. Follow its axis through
    # five adjacent bands, allowing either direction but no reversals.
    path = []
    for band in np.array_split(mask[15:65, 12:88], 5):
        _, xs = np.nonzero(band)
        if len(xs) < 30 or len(xs) > 250:
            break
        lo, mid, hi = np.percentile(xs, (15, 50, 85))
        if hi - lo > 27:
            break
        path.append(mid)
    if len(path) == 5 and abs(path[0] - 38) < 12:
        step = np.diff(path)
        if 12 < abs(path[-1] - path[0]) < 31 and max(abs(step)) < 10 and (
                min(step) > 0 or max(step) < 0):
            return True
    rows = mask[15:85, 34:66]
    widths = rows.sum(1)
    centers = np.arange(32)
    span = np.where(rows, centers, -1).max(1) - np.where(rows, centers, 32).min(1) + 1
    single = (widths >= 3) & (widths <= 16) & (span <= widths + 2)
    split = (span >= widths + 4) & (widths >= 5) & (span > 12)
    if split[15:].sum() > 10 or (widths[:25] > 23).sum() >= 6:
        return False
    return bool(single[23:].sum() >= 26 or (
        single[:35].sum() >= 10 and single[20:44].sum() >= 5 and
        np.median(widths[20:34]) < np.median(widths[:14])
    ))


def neck(im, pose, d, a, marks):
    acc = _affirmative(a["description"]["accessory"])
    focus = a.get("focus", {})
    words = hints(a)
    if (d["tie"] or d["sailor"] or d["scarf"] != "none" or d["high_collar"]
            or d["compact"] or marks.get("braces") or marks.get("workshirt")
            or d["accents"].get("piping") or d["finishing"].get("ribbon")
            or d["tailoring"].get("edging") or d["couture"].get("ribbon")):
        return
    if d["bow"]:
        if re.search(r"bow (?:on|at) (?:the )?(?:apron|waist|belt|back)", acc) and not re.search(
                r"neck|collar|bow tie", words):
            d["bow"] = None
            marks.pop("ribbon", None)
            return "waist_bow"
        if not re.search(r"\b(?:neck[ -]?)?tie\b", acc) or re.search("ribbon|bow|scarf", words):
            return
        patch = window(im, pose)
        if patch and strand(*patch, d["bow"]):
            d.update(tie=d["bow"], bow=None)
            marks.pop("ribbon", None)
            return "one_tail"
    elif focus.get("tie", "").lower().startswith("yes") and d["top"] in ("shirt", "jacket", "knit"):
        # Require two observations. Exclude ties at the waist or in the hair.
        for source, color, _ in captions(a):
            if source == "detail" and color is not None and not re.search(
                    "sash|cravat|scarf|neckerchief|brooch|apron", words):
                d["bow"] = to_hex(color)
                return "collar_bow"


def hem(d, a, lines, marks):
    if (d["arm_length"] != "long" or d["rolled"] or d["glove"] or d["bare"]
            or not a.get("focus", {}).get("arms", "").startswith("A")
            or d["top"] not in ("shirt", "tee", "knit") or len(lines) != 2
            or any(h["kind"] for h in d["handwear"].values())
            or marks.get("long") or marks.get("pocket")
            or d["accents"].get("shirt") or d["features"].get("contrast_cuffs")
            or re.search(r"roll|folded cuff|elbow.length", hints(a))):
        return
    # A bent arm can hide one of the elbows. Require a visible early edge
    # and a second measurement that doesn't extend beyond the elbow.
    arms = list(lines.values())
    if all(x["valid"] > .78 and 3 <= (x["edge"] or 0) <= 18 for x in arms) and any(
        x["edge"] < 15 and x["forearm"] > .80 and x["elbow_cloth"] < .2 for x in arms
    ):
        d["arm_length"] = "short"
        return "upper_hem"


def length(patch, d):
    """Track both sides of the neck independently, ignoring isolated outline pixels."""
    if patch is None:
        return
    art, mask = patch
    pigment = (np.linalg.norm(art - rgb(d["hair"]), axis=2) < 55) & mask
    pigment &= np.linalg.norm(art - rgb(d["outer"]), axis=2) > 30
    sides = [pigment[:, :36], pigment[:, 64:]]
    def coverage(start, end):
        return max(int((p[start:end].sum(1) >= 4).sum()) for p in sides)
    if coverage(0, 22) >= 7:
        return "long" if coverage(20, 48) >= 10 else "shoulders"
    return "crop"


def combine(im, old, a, pose, info):
    revised, marks = refine(im, old, a, pose, info)
    d = (deepcopy(revised) if revised.get("version") == "5.9"
         else dict(unpack(revised, info), version="5.9", couture={}))
    decisions = []
    if pose and a["description"]["framing"] == "full":
        decisions = [v for v in (neck(im, pose, d, a, marks),
                                 hem(d, a, info["profiles"], marks)) if v]
        words = hints(a)
        hair = (a["description"]["hair"] + " " + a.get("focus", {}).get("cut", "")).lower()
        if d["wear"] == "specs" and not d["beard"]:
            if d["updo"] == "bun" and "bun" in hair:
                marks.update(rim=True, crown=True)
            elif d["fringe"] == "classic" and re.search("curl|wave|wavy", hair):
                if d["haircut"] == "waves" and "shoulder" in hair:
                    extent = length(window(im, pose), d)
                    if extent:
                        if extent == "crop" and d["finishing"].get("waves"):
                            marks.pop("locks", None)
                            marks.pop("knot", None)
                        else:
                            marks["locks"] = extent
                if marks.get("locks") and re.search(r"\bred (?:rim|frame|glasses|eyeglasses)", words):
                    marks["ruby"] = True
        for side, hand in d["handwear"].items():
            if hand["kind"] == "band" and ("watch" in words or d["finishing"].get("watch") == side):
                marks["dial"] = side
        if marks.get("locks") and d["tie"] and d["top"] == "shirt":
            marks["knot"] = True
    meta = dict(info, ends={k:d[k] for k in info["ends"]},
                **{k:d[k] for k in ("handwear", "sailor", "compact", "updo", "features",
                                     "accents", "finishing", "tailoring", "couture")},
                decisions=decisions, details60=marks)
    if not decisions and not marks:
        return old, meta
    return dict(d, version="6.0", details60=marks), meta


def read_design(reference, reviewer):
    old, a = previous(reference, reviewer)
    d, info = combine(prepare(reference), old, a, a["pose55"], a["local59"])
    delta = changes(old, d)
    return d, dict(a, reader="6.0", local60=info, changes60=delta, since59=delta)
