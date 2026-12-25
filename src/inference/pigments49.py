"""Use measured garment swatches, with separate support for the sleeves and centre."""

import numpy as np
from src.inference.details import rgb
from src.inference.reference import subject
from src.inference.wardrobe import to_hex


def gap(a, b):
    return np.linalg.norm(np.subtract(a, b, dtype=float), axis=-1)


def pigments(image, d, ev, m):
    if not ev:
        return []
    pic, mask = subject(image)
    w, h = ev["scale"]
    cx, cy = ev["origin"]
    step = max(1, int(h / 115))
    rows, cols = np.nonzero(mask[::step, ::step])
    u, v = (cols * step - cx) / w, (rows * step - cy) / h
    area = (abs(u) < 0.55) & (v > -0.02) & (v < 0.82)
    if area.sum() < 80:
        return []
    u, v = u[area], v[area]
    p = np.asarray(pic.convert("RGB"))[rows[area] * step, cols[area] * step].astype(float)
    # Don't include cheek, neck and hand tones in the fabric sample.
    face = m.get("face", rgb(d["skin"]))
    skin = (gap(p, face) < 36) & (p[:, 0] > p[:, 2] + 12) & (p[:, 0] > p[:, 1])
    hair = (gap(p, rgb(d["hair"])) < 28) & (abs(u) > 0.32) & (v < 0.38)
    keep = ~(skin | hair)
    p, u, v = p[keep], u[keep], v[keep]
    if len(p) < 60:
        return []
    # Group close shades before ranking. Fixed bin boundaries alone split
    # gradients and can make a tiny flat-coloured badge win the vote.
    bins = (p // 20).astype(np.int32) @ np.array([169, 13, 1])
    counts = np.bincount(bins)
    pool = np.ones(len(p), bool)
    out = []
    zones = (u < -0.16, abs(u) <= 0.16, u > 0.16)
    for idx in np.argsort(-counts, kind="stable")[:32]:
        if counts[idx] < max(3, len(p) * 0.005):
            break
        seed = (bins == idx) & pool
        if not seed.any():
            continue
        center = np.median(p[seed], axis=0)
        cluster = (gap(p, center) < 44) & pool
        if cluster.mean() < 0.025:
            continue
        color = np.rint(np.median(p[cluster], axis=0)).astype(int)
        cluster = (gap(p, color) < 47) & pool
        pool &= ~cluster
        share = [round(float(cluster[z].mean()), 3) if z.any() else 0 for z in zones]
        out.append(
            dict(
                ink=to_hex(color),
                share=round(float(cluster.mean()), 3),
                bands=share,
                levels=int(len(np.unique((v[cluster] * 6).astype(int)))),
            )
        )
    return sorted(out, key=lambda r: -r["share"])[:7]
