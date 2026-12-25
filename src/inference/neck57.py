"""Shoulder-relative ribbon detection. Check for two loops or separated fabric tails."""

import re

import numpy as np
from PIL import Image

from src.inference.auto42 import _affirmative
from src.inference.details import rgb
from src.inference.neck52 import captions
from src.inference.reference import subject
from src.inference.wardrobe import to_hex


def window(im, pose):
    # Estimate scale from the shoulder separation, independent of long sleeves and hair.
    if not pose or not pose.get("joints"):
        return
    shoulder = np.array([pose["joints"][k][0] for k in ("left", "right")])
    w = abs(shoulder[0, 0] - shoulder[1, 0])
    if w < 20 or min(shoulder[:, 2]) < 0.44:
        return
    x, y = shoulder.mean(0)[:2]
    image, mask = subject(im)
    if list(image.size) != pose["size"]:
        raise ValueError("Shoulder coordinates outside the source frame")
    box = tuple(round(n) for n in (x - 0.5 * w, y - 0.35 * w, x + 0.5 * w, y + 0.6 * w))
    art = np.asarray(
        image.convert("RGB").crop(box).resize((100, 95), Image.Resampling.BILINEAR), float
    )
    valid = np.asarray(Image.fromarray(mask).crop(box).resize((100, 95)), bool)
    return art, valid


def morphology(region):
    # Count rows with two strips that converge towards a knot. A regular
    # tie usually remains one wide strip all the way down the shirt.
    height, width = region.shape
    y, x = np.nonzero(region)
    if len(y) < 35 or len(y) > height * width * 0.50:
        return {}
    middle = int(np.median(x[y < height * 0.67])) if (y < height * 0.67).any() else width // 2
    middle = int(np.clip(middle, width // 2 - 12, width // 2 + 12))
    use = region[:, middle - 19 : middle + 20]
    hits = use.sum(1)
    mid = use[:, 16:23].sum(1)
    support = np.minimum(use[:, 3:16].sum(1), use[:, 23:-3].sum(1))
    wings = (support >= 4) & (mid >= 3) & (hits < 32)
    # Restrict paired tails to compact strips with an actual gap between them.
    loc = np.arange(39)
    first = np.where(use, loc, 39).min(1)
    last = np.where(use, loc, -1).max(1)
    span = last - first + 1
    segments = (np.diff(np.pad(use.astype(int), ((0, 0), (1, 1))), axis=1) == 1).sum(1)
    split = (
        (segments == 2)
        & (span >= 8)
        & (span <= 29)
        & (hits >= 4)
        & (span - hits >= 2)
        & (first < 21)
        & (last > 17)
    )
    knot = np.convolve(((mid >= 3) & (hits <= 16)).astype(int), np.ones(5, int), "same")
    below = np.convolve(np.pad(split, (0, 15)), np.ones(16, int), "valid")
    return dict(
        wings=int(wings.sum()),
        tails=int(max(below[knot >= 2], default=0)),
        fill=round(len(x) / region.size, 3),
        center=middle,
    )


def inspect(im, pose, d, a):
    if d.get("bow") or d.get("sailor") or d.get("high_collar") or d.get("scarf") != "none":
        return {}
    text = a["description"]
    detail = a.get("focus", {}).get("detail", "")
    phrases = " ".join(_affirmative(t) for t in (text["top"], text["accessory"], detail))
    hints = list(captions(a))
    certain = any(h[2] for h in hints)
    if not (certain or hints or d.get("tie") or "ruffled collar" in phrases):
        return {}
    patch = window(im, pose)
    if patch is None:
        return {}
    art, mask = patch
    y, x = np.ogrid[:95, :100]
    color = next((v for _, v, _ in hints if v is not None), None)
    if color is None and d.get("tie"):
        color = rgb(d["tie"])
    white = color is None and "white ruffled collar" in phrases
    if white:
        color = (235, 235, 235)
    if color is None:
        return {}
    p = np.array(color, float)
    # For dark threads retain hue information, but allow the sampled
    # pigment to be darker and more muted than the caption palette.
    lum = art.mean(2)
    spread = art.max(2) - art.min(2)
    if np.ptp(p) < 28:
        match = ((lum > 180) & (spread < 34)) if p.mean() > 160 else ((lum < 90) & (spread < 43))
    else:
        tint = p - p.mean()
        chroma = art - lum[:, :, None]
        cosine = (
            chroma @ tint / (np.linalg.norm(tint) * np.maximum(1, np.linalg.norm(chroma, axis=2)))
        )
        match = (cosine > 0.68) & (spread > 17) & (np.abs(lum - p.mean()) < 100)
    match &= mask
    if not (np.ptp(p) < 28 and p.mean() > 160):
        match &= np.linalg.norm(art - rgb(d["skin"]), axis=2) > 43
    clip = match[10:82, 16:84]
    rec = morphology(clip)
    if not rec:
        return {}
    core = match & (abs(x - 50) < 14) & (y > 12) & (y < 62)
    if core.sum() < 28:
        return {}
    ink = to_hex(np.median(art[core], axis=0).astype(int))
    tie = bool(d.get("tie"))
    blocked = bool(re.search(r"scarf|sash|cravat|neckerchief|choker|sailor|brooch", phrases))
    thread = np.array(rgb(ink), float)
    warm_skin = thread[0] > 167 and thread[0] > thread[1] + 12 and thread[1] > thread[2] + 7
    neutral = np.ptp(thread) < 15
    strong = not warm_skin and (rec["tails"] >= 6 or 4 <= rec["wings"] <= 16 and not neutral)
    # Require more evidence before replacing a detected necktie.
    take = not blocked and (
        (not tie and certain and strong)
        or (
            tie
            and not warm_skin
            and abs(rec["center"] - 34) < 10
            and rec["tails"] >= 10
            and (rec["wings"] >= 3 or rec["fill"] < 0.10)
            and rec["fill"] < 0.23
            and not neutral
        )
        or (not tie and white and rec["tails"] >= 7 and 4 <= rec["wings"] < 44)
    )
    return dict(rec, ink=ink, certain=certain, replace=tie, accept=bool(take))
