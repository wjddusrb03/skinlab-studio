"""Measure bands of exposed skin along either arm, independently of wrist color."""

import numpy as np
from src.inference.auto47 import _face
from src.inference.reference import subject
from src.inference.details import rgb
from src.inference.wardrobe import to_hex


def trace(x, y, skin, area):
    # Each row spans 8% of torso height. Cells overlap by half a cell,
    # allowing the arm to slope outward or back in by 20% of torso width.
    zone = skin & (x >= 0.24) & (x < 1.44) & (y >= -0.08) & (y < 1.04)
    ix = ((x[zone] - 0.24) / 0.10).astype(int).clip(0, 11)
    iy = ((y[zone] + 0.08) / 0.08).astype(int).clip(0, 13)
    n = np.bincount(iy * 12 + ix, minlength=168).reshape(14, 12)
    mask = (n[:, 1:] + n[:, :-1]) >= max(3, 0.004 * area)
    last = np.zeros(11, int)
    peak = high = 0
    start = None
    for i, row in enumerate(mask):
        # Start near the shoulder line, not at a floating hand or far-off prop.
        prior = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(last, 2), 5), axis=1)
        last = (prior + 1) * row * ((prior > 0) | (np.arange(11) < 6))
        length = int(last.max())
        if length > peak:
            peak, start = length, i - length + 1
        if i <= 6:
            high = max(high, length)
    return dict(run=peak, upper=high, start=start)


def patch(x, y, p, area, sleeve):
    # Compact red textile motif framed by light stitches, surrounded by
    # the sleeve's own color. Map image right to the wearer's left.
    r, g, b = p.T
    red = (r > 113) & (r > g + 48) & (r > b + 32)
    zone = (abs(x) > 0.28) & (abs(x) < 0.8) & (y > 0.08) & (y < 0.62)
    marks = red & zone
    if not max(6, 0.0005 * area) <= marks.sum() < 0.014 * area:
        return
    u, v = np.median(x[marks]), np.median(y[marks])
    core = (abs(x - u) < 0.068) & (abs(y - v) < 0.055)
    around = (abs(x - u) < 0.11) & (abs(y - v) < 0.12) & ~core
    if (core & marks).sum() < 0.8 * marks.sum() or around.sum() < 10:
        return
    light = (p.min(axis=1) > 151) & (np.ptp(p, axis=1) < 58)
    base = np.linalg.norm(p - rgb(sleeve), axis=1) < 53
    if (light & core).sum() >= 3 and base[around].mean() > 0.45:
        return dict(
            badge="sleeve_left" if u > 0 else "sleeve_right",
            badge_ink=to_hex(np.median(p[core & marks], axis=0).astype(int)),
        )


def chest(x, y, p, area, outer):
    # A contrasting print on a pale rectangle. Never infer letters.
    r, g, b = p.T
    marks = (
        (r > 90)
        & (r > g + 42)
        & (r > b + 30)
        & (abs(g - b) < 24)
        & (abs(x) < 0.28)
        & (y > 0)
        & (y < 0.4)
        & (g < 100)
    )
    if not max(8, 0.0007 * area) <= marks.sum() < 0.012 * area:
        return
    u, v = np.median(x[marks]), np.median(y[marks])
    if abs(u) < 0.045 or np.ptp(np.percentile(y[marks], [10, 90])) > 0.095:
        return
    strip = (abs(x - u) < 0.115) & (abs(y - v) < 0.06)
    light = (p.min(axis=1) > 157) & (np.ptp(p, axis=1) < 65)
    fabric = (abs(x - u) < 0.15) & (y > v + 0.06) & (y < v + 0.20)
    if (strip & light).sum() < 0.002 * area or (strip & marks).sum() < 0.55 * marks.sum():
        return
    if fabric.sum() and (np.linalg.norm(p[fabric] - rgb(outer), axis=1) < 53).mean() > 0.55:
        return dict(
            badge="chest_left" if u > 0 else "chest_right",
            badge_ink=to_hex(np.median(p[strip & marks], axis=0).astype(int)),
        )


def measure(im, d, ev):
    if not ev.get("origin") or not ev.get("scale"):
        return {}
    u, v = ev["origin"]
    w, h = ev["scale"]
    if min(w, h) < 28:
        return {}
    crop, mask = subject(im)
    yy, xx = np.nonzero(mask)
    x, y = (xx - u) / w, (yy - v) / h
    sel = (abs(x) < 1.45) & (y >= -0.5 * v / h) & (y < 1.05)
    x, y = x[sel], y[sel]
    p = np.asarray(crop.convert("RGB"))[yy[sel], xx[sel]].astype(np.float32)
    data = {}
    if d["top"] in ("hoodie", "tee") and d.get("badge", "none") == "none":
        data["patch"] = patch(x, y, p, w * h, d["sleeve"]) or chest(x, y, p, w * h, d["outer"])
    face = _face(p, x, y, v / h)
    if face is None:
        return data
    # Give chromaticity more weight than brightness, to tolerate skin
    # shadows. Competing cloth and hair swatches veto ambiguous pixels.
    shift = (p - face).mean(axis=1).clip(-46, 12)
    gap = np.linalg.norm(p - face - shift[:, None] * 0.75, axis=1)
    cloth = np.minimum.reduce(
        [np.linalg.norm(p - rgb(d[k]), axis=1) for k in ("outer", "sleeve", "hair")]
    )
    skin = (
        (gap < 39)
        & (gap + 5 < cloth)
        & (p[:, 0] - p[:, 2] > 11)
        & (p[:, 0] >= p[:, 1])
        & (p[:, 1] + 13 >= p[:, 2])
    )
    data.update(
        face=[round(float(c)) for c in face],
        left=trace(-x, y, skin, w * h),
        right=trace(x, y, skin, w * h),
    )
    return data
