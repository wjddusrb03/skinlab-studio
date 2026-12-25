"""Arm-relative white bands, sleeve linings and paired sportswear borders."""

import numpy as np

from .auto55 import distance
from .details import rgb
from .wardrobe import to_hex


def neutral_sections(pixels, mask, arm):
    _, elbow, wrist = arm
    axis = elbow - wrist
    length = np.linalg.norm(axis)
    if length < 10:
        return None
    normal = np.array([-axis[1], axis[0]]) / length
    positions = wrist + np.linspace(-0.05, 0.96, 17)[:, None, None] * axis
    grid = positions + normal * np.linspace(-0.17, 0.17, 13)[:, None] * length
    # Count distinct foreground samples at each fraction of the bone.
    # Duplicate coordinates on a coarse image cannot outvote their neighbours.
    levels = []
    for line in grid:
        x, y = np.unique(np.rint(line).astype(int), axis=0).T
        valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        x, y = x[valid], y[valid]
        data = pixels[y, x][mask[y, x]]
        if len(data) < max(2, len(line) * 0.14) or len(data) < 0.44 * len(x):
            levels.append(None)
            continue
        pale = data[(np.ptp(data, axis=1) < 29) & (data.min(1) > 169)]
        levels.append(
            to_hex(np.median(pale, axis=0).astype(int)) if len(pale) >= 0.30 * len(data) else None
        )
    return levels


def pale_cuff(pixels, mask, arm):
    marks = neutral_sections(pixels, mask, arm)
    if not marks or sum(map(bool, marks)) < 9 or not any(marks[:4]) or not any(marks[-5:]):
        return
    return to_hex(np.median([rgb(c) for c in marks if c], axis=0).astype(int))


def band_pair(pixels, mask, arms, samples):
    if len(samples) != 2:
        return
    colors = {}
    for side, arm in arms.items():
        m = samples[side]
        if not m["reliable"] or m["palm"]["skin"] < 0.32 or m["palm"]["light"] > 0.29:
            return
        marks = neutral_sections(pixels, mask, arm)
        if not marks or sum(map(bool, marks[:6])) < 2 or sum(map(bool, marks[7:])) > 1:
            return
        colors[side] = to_hex(np.median([rgb(t) for t in marks[:6] if t], axis=0).astype(int))
    if distance(*colors.values()) < 38:
        return colors


def narrow_piping(pixels, mask):
    """Narrow light stripe inside each dark outer seam. Allow breaks at creases."""
    h, w = mask.shape
    section = slice(round(h * 0.61), round(h * 0.84))
    m = mask[section]
    if m.shape[0] < 15 or w < 20:
        return False
    p = pixels[section]
    pale = m & (p.min(2) > 151) & (np.ptp(p, axis=2) < 38)
    if pale.sum() > 0.19 * m.sum():
        return False
    for sign in [1, -1]:
        mt = m[:, ::sign]
        edge = mt.argmax(1)
        span = np.arange(w)[None, :] - edge[:, None]
        core = (span > w * 0.05) & (span < w * 0.18) & mt
        dark = core & (p[:, ::sign].mean(2) < 144)
        stripe = (span <= w * 0.10) & pale[:, ::sign]
        seen = stripe.any(1) & dark.any(1)
        if seen.mean() < 0.42 or any(b.mean() < 0.22 for b in np.array_split(seen, 3)):
            return False
    return True


def shoulder_trim(pixels, mask, arms, d):
    a, b = [arm[0] for arm in arms.values()]
    w = abs(a[0] - b[0])
    if w < 28:
        return
    x, y = (a + b) * 0.5
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    roi = mask & (abs(yy - y) < 0.30 * w) & (abs(xx - x) < 0.44 * w)
    cloth = rgb(d["outer"])
    skin = rgb(d["skin"])
    values = []
    for region in (roi & (xx < x), roi & (xx >= x)):
        p = pixels[region]
        if len(p) < 25:
            return
        trim = p[
            (np.linalg.norm(p - cloth, axis=1) > 72)
            & (np.linalg.norm(p - skin, axis=1) > 62)
            & (np.ptp(p, axis=1) > 63)
        ]
        if not 0.025 < len(trim) / len(p) < 0.34:
            return
        values.append(to_hex(np.median(trim, axis=0).astype(int)))
    if distance(*values) < 36:
        return values[0]
