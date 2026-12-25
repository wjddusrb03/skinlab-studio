"""Fuse local vision, CLIP and measured swatches into an editable Classic design."""

from __future__ import annotations

import re

import numpy as np

from src.inference.brief_read import to_design
from src.inference.details import rgb
from src.inference.reference import analyze, prepare, subject
from src.inference.wardrobe import hint, sample, to_hex


def _yes(text):
    return bool(re.match(r"^yes\b", text.strip(), re.I))


def _affirmative(text):
    """Discard denials before looking for accessory words."""
    return re.split(r"\b(?:no|not|without|none|absent)\b", text.lower())[0]


def _tone(value):
    return float(np.mean(rgb(value)))


def _eyes(d, info, focus, evidence):
    item = evidence.get("regions", {}).get("eyes", {})
    local = item.get("detail", {}).get("cover")
    scores = item.get("similarities", {})
    vote = max(scores, key=scores.get) if scores else None
    if d["wear"] in {"hood", "beret"}:
        return
    if _yes(focus["band"]) and (
        local == "blindfold" or vote == "blindfold" or "mask" in info["headwear"].lower()
    ):
        d["wear"] = "band"
    elif d["wear"] not in {"band", "shades"}:
        if _yes(focus["specs"]) and (
            vote == "glasses" or local == "glasses" or d["wear"] == "specs"
        ):
            d["wear"] = "specs"
        elif d["wear"] == "specs" and vote == "bare" and not _yes(focus["specs"]):
            d["wear"] = "none"
    iris = hint(focus["iris"])
    if iris and d["wear"] not in {"band", "shades", "specs"}:
        # A crop often includes hair and lashes. Keep a muted midtone unless
        # both answers agree. Preserve distinctive colors from the full figure.
        global_iris = hint(info["eyes"])
        if global_iris == hint("brown") and iris != global_iris:
            cool = hint("gray") if "black and white" in focus["iris"].lower() else iris
            d["iris"] = to_hex((0.38 * np.array(cool) + 0.62 * np.array([54, 82, 74])).astype(int))


def _hair(d, info, focus, pixels, mask, y):
    # The cap of the silhouette avoids the cheeks, which can dominate the old hair crop.
    if d["wear"] in {"beret", "hood"} or d["beard"]:
        return "classic"
    hair = info["hair"].lower()
    if d["wear"] == "band" or re.search("white|gray|grey|silver|platinum", hair):
        r, g, b = pixels.transpose(2, 0, 1)
        crown = pixels[mask & (y < 0.064) & (r - b < 13) & (g > 100)]
        if len(crown) >= 12:
            d["hair"] = to_hex(np.percentile(crown, 55, axis=0).astype(int))
    tied = _affirmative(focus["tied"])
    detail = _affirmative(focus["cut"])
    if re.search(r"\bbraid(?:s|ed)?\b", tied + " " + hair):
        d["haircut"] = "bob"
        return "braid"
    if re.search(r"\b(?:topknot|bun|ponytail|top knot)\b", tied) or d["haircut"] == "bun":
        d["haircut"] = "bun"
        return "knot"
    if d["haircut"] == "coils" and re.search("long|shoulder", detail):
        d["haircut"] = "waves"
    if d["haircut"] in {"waves", "coils"}:
        return "classic"
    if "spik" in hair or ("spik" in detail and "middle" not in detail):
        d["haircut"] = "crop"
        return "spikes"
    if d["wear"] == "specs" and d["haircut"] == "sweep":
        return "swept"
    # A reported shoulder-length style needs a lock at the nape. Otherwise
    # short cuts are often confused with a bob when the collar is high.
    nape = mask & (y > 0.145) & (y < 0.205)
    strand = np.linalg.norm(pixels - rgb(d["hair"]), axis=2) < 32
    fall = bool((nape & strand).sum() > 0.075 * max(nape.sum(), 1))
    if "bob" in hair or (
        re.search(r"shoulder|chin.length|bob\b", detail)
        and (fall or "short" not in hair or d["wear"] == "band" or "wavy" in detail)
    ):
        d["haircut"] = "bob"
        lower = mask & (y > 0.175) & (y < 0.20)
        if "long" in detail and (lower & strand).sum() > 0.05 * max(lower.sum(), 1):
            return "straight"
        if "bangs" in hair:
            return "classic"
        return "bob"
    if "parted in the middle" in detail or "parted" in hair:
        return "part"
    return "classic"


def _patch(pixels, mask, x, y, center, base):
    """Look for a small, saturated patch isolated within the shirt or sleeve."""
    hue = pixels.max(2) - pixels.min(2)
    torso = mask & (y > 0.205) & (y < 0.38)
    vivid = torso & (hue > 48) & (np.linalg.norm(pixels - base, axis=2) > 95)
    # Exclude bare skin and warm shadows from a light or neutral shirt.
    r, g, b = pixels.transpose(2, 0, 1)
    vivid &= ~((r > g) & (g > b + 12) & (r - g < 75))
    # Even a small red mark can disappear in JPEG compression. Prefer
    # the strongest local hue, not a blend with a white patch border.
    red = torso & (r > 98) & (r > g * 1.45) & (r > b * 1.18) & (abs(g - b) < 36)
    if red.sum() >= 5 and base[0] < base[1] * 1.45:
        vivid = red
    count = int(vivid.sum())
    if count < 5 or count > torso.sum() * 0.06:
        return "none", None
    # A small motif survives rescaling. Long straps, lapels and outliers should not.
    u, v = float(np.median(x[vivid])), float(np.median(y[vivid]))
    near = vivid & (abs(x - u) < 0.11) & (abs(y - v) < 0.04)
    if near.sum() < 0.55 * count or abs(u - center) < 0.035:
        return "none", None
    candidates = pixels[near]
    saturation = np.ptp(candidates, axis=1)
    color = np.median(candidates[saturation >= np.percentile(saturation, 70)], axis=0)
    color = np.clip((color - color.mean()) * 1.25 + color.mean(), 0, 255).astype(int)
    pos = ("sleeve" if abs(u - center) > 0.25 else "chest") + ("_left" if u > center else "_right")
    return pos, to_hex(color)


def _neckwear(d, info, focus, pixels, mask, x, y, center):
    visible_text = " ".join(info[k] for k in ("accessory", "top", "inner")).lower()
    detail = _affirmative(focus["detail"])
    text = visible_text + " " + detail
    if d["scarf"] != "none" or "bow tie" in text:
        return None
    named = re.search(r"\b(?:neck[ -]?)?tie\b", text)
    if not named and not (
        _yes(focus["tie"]) and re.search(r"shirt|suit|blazer|jacket|blouse", text)
    ):
        return None
    if named and not _yes(focus["tie"]) and "tie" not in visible_text:
        return None
    # Measure a strip under the chin. A light tie against dark fabric
    # requires an explicit color cue; suit lapels often expose a white shirt.
    tones = pixels[mask & (abs(x - center) < 0.15) & (y > 0.19) & (y < 0.34)]
    color = re.search(r"\b(\w+) (?:neck)?tie\b", text)
    target = hint(color[1]) if color else None
    if target is not None and len(tones):
        nearby = tones[np.linalg.norm(tones - target, axis=1) < 82]
        return to_hex(sample(nearby, target, target))
    return "#22212b"


def _ankle_length(mask):
    # Long skirts cover the space between the knees. Barely touching legs
    # alone must not change trousers into a skirt.
    h, w = mask.shape
    scale = np.quantile(mask.sum(1), 0.96)
    span = mask[int(0.69 * h) : int(0.80 * h)]
    if not len(span) or not scale:
        return False
    return bool(
        np.median(span.sum(1)) > scale * 0.70
        and span[:, int(0.4 * w) : int(0.60 * w)].mean() > 0.85
    )


def compose(image, info, evidence):
    focus = evidence.get("focus", {})
    full = info["framing"] == "full" or _yes(focus.get("feet", ""))
    required = {
        "band",
        "specs",
        "iris",
        "cut",
        "tied",
        "tie",
        "detail",
        "arms",
        "lower",
        "feet_style",
    }
    if (
        not full
        or info["framing"] == "portrait"
        or not required.issubset(focus)
        or evidence.get("segmentation") == "uncertain"
    ):
        return to_design(image, info, evidence)
    info = dict(info, framing="full")
    d = to_design(image, info, evidence)
    picture, mask = subject(image)
    pixels = np.asarray(picture, dtype=float)
    rows, cols = np.indices(mask.shape)
    y = rows / mask.shape[0]
    x = cols / mask.shape[1]
    head = x[mask & (y < 0.105)]
    center = float(np.median(head)) if head.size else 0.5
    _eyes(d, info, focus, evidence)
    cut = _hair(d, info, focus, pixels, mask, y)
    tie = _neckwear(d, info, focus, pixels, mask, x, y, center)
    detail = _affirmative(focus["detail"])
    upper = info["top"].lower()
    evidence_text = upper + " " + detail
    if d["top"] == "jacket" and hint(info["inner"]):
        d["inner"] = to_hex(hint(info["inner"]))
    raised = bool(re.search(r"high collar|stand.up collar|turtleneck", evidence_text))
    short = bool(re.match(r"^a\b", focus["arms"].strip(), re.I))
    if tie:
        tailored = bool(re.search("suit|blazer|sport coat", evidence_text))
        d["top"] = "jacket" if tailored else "shirt"
        if tailored:
            d["inner"] = to_hex(hint(info["inner"]) or (240, 232, 217))
    elif (
        short
        and not re.search("long.sleeve|overcoat|blazer|cardigan|jacket", evidence_text)
        and d["top"] not in {"coat", "varsity"}
    ):
        d["top"] = "tee"
    elif raised and d["scarf"] == "none" and d["top"] not in {"coat", "varsity", "zip", "hoodie"}:
        d["top"] = "knit"
    elif d["top"] == "field" and re.search(r"chest pockets|denim|button.up", detail):
        d["top"] = "shirt"
    if d["top"] not in {"varsity", "puffer"}:
        d["sleeve"] = d["outer"]
    skirt = d["legs"] == "pleats"
    long_skirt = (
        skirt
        and _ankle_length(mask)
        and bool(re.search("long|ankle|maxi", info["bottom"] + " " + focus["lower"], re.I))
    )
    double = bool(re.search(r"gold(?:en)? (?:metal )?buttons|double.breasted", evidence_text))
    patch, color = "none", None
    if d["top"] in {"tee", "hoodie", "zip"} and d["scarf"] == "none":
        patch, color = _patch(pixels, mask, x, y, center, rgb(d["outer"]))
    if d["legs"] == "jeans" and not tie and re.search("loose|baggy|wide.leg", focus["lower"], re.I):
        d["legs"] = "wide"
    if d["footwear"] == "sneakers" and re.search(
        r"dress|loaf|oxford|formal", focus["feet_style"], re.I
    ):
        d["footwear"] = "loafers"
    foot = pixels[mask & (y > 0.953)]
    if len(foot) and d["footwear"] == "sneakers":
        pale = (foot.min(1) > 150).mean()
        if pale < 0.10 and "sneaker" not in info["shoes"].lower() and _tone(d["shoe"]) < 90:
            d["footwear"] = "loafers"
        elif pale > 0.23 and _tone(d["shoe"]) < 165:
            dark = foot[foot.max(1) < 100]
            if len(dark) > 0.10 * len(foot) and np.ptp(rgb(d["shoe"])) < 25:
                d["shoe"] = to_hex(np.median(dark, axis=0).astype(int))
    hood_ink = None
    if d["wear"] == "hood" and "hood" in evidence_text:
        cap = pixels[mask & (y < 0.075)]
        hood = sample(cap, rgb(d["outer"]))
        if "zip" in evidence_text:
            d["top"] = "zip"
        if np.linalg.norm(np.subtract(hood, rgb(d["outer"]))) > 65 and d["scarf"] == "none":
            hood_ink = to_hex(hood)
    if raised and d["scarf"] == "none":
        body = pixels[mask & (y > 0.19) & (y < 0.42)]
        if len(body):
            accent = (
                hint(detail.split("accent")[0].split("with")[-1]) if "accent" in detail else None
            )
            ink = np.percentile(body, 86, axis=0).astype(int)
            if accent is not None:
                # Look for the smaller accent cluster outside the main dye.
                small = body[
                    (np.linalg.norm(body - accent, axis=1) < 76)
                    & (np.linalg.norm(body - rgb(d["outer"]), axis=1) > 48)
                ]
                if len(small) > max(5, 0.003 * len(body)):
                    ink = np.percentile(small, 65, axis=0).astype(int)
            d["accent"] = to_hex(ink)
    d.update(
        version="4.2",
        fringe=cut,
        tie=tie,
        high_collar=bool(raised and not tie and d["top"] == "knit"),
        long_skirt=long_skirt,
        double_buttons=double and (tie is not None or "double" in evidence_text),
        badge=patch,
        badge_ink=color,
        hood_ink=hood_ink,
        band_ink=to_hex(hint(info["headwear"]) or (23, 21, 31)) if d["wear"] == "band" else None,
        pockets="pocket" in detail,
    )
    return d


def read_design(reference, reviewer):
    image = prepare(reference)
    evidence = {}
    info = analyze(
        image, details=True, reviewer=reviewer, audit=evidence, garment=True, focused=True
    )
    evidence["segmentation"] = image.info.get("segmentation", "uncertain")
    design = compose(image, info, evidence)
    if design["version"] == "4.2" and info["framing"] != "full":
        evidence["initial_description"] = info
        info = dict(info, framing="full")
    evidence["description"] = info
    return design, evidence
