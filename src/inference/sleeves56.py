"""Trace cross sections of the upper arm and forearm, separately for each side."""

import numpy as np
from src.inference.details import rgb
from src.inference.reference import subject
from src.inference.wardrobe import to_hex


def sections(pixels, mask, start, end, span, d):
    # Narrow strips normal to each bone avoid measuring an entire torso or bag.
    axis = end - start
    normal = np.array([-axis[1], axis[0]]) / max(1.0, np.linalg.norm(axis))
    grid = (
        start
        + np.linspace(0.055, 0.97, 18)[:, None, None] * axis
        + np.linspace(-0.115, 0.115, 13)[:, None] * span * normal
    )
    x, y = np.rint(grid).astype(int).transpose(2, 0, 1)
    h, w = mask.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    valid &= mask[y, x]
    p = pixels[y, x]

    def diff(color):
        delta = p - np.asarray(rgb(color))
        # Allow a shading offset, but penalize gray fabric that merely has
        # the same luminance as a shadow on the skin.
        shift = np.mean(delta, axis=2, keepdims=True).clip(-42, 22)
        return np.linalg.norm(delta - 0.65 * shift, axis=2)

    skin = diff(d["skin"])
    cloth = np.minimum(diff(d["outer"]), diff(d["sleeve"]))
    warm = (p[:, :, 0] > p[:, :, 2] + 10) & (p[:, :, 0] >= p[:, :, 1])
    expose = warm & (skin < 33) & ((skin + 5 < cloth) | (skin < 10))
    fabric = (cloth < 22) & (cloth + 6 < skin)

    def fraction(flag):
        return (valid & flag).sum(axis=1) / np.maximum(7, valid.sum(axis=1))

    return fraction(expose), fraction(fabric), np.median(p, axis=1), valid.sum(1)


def trace(im, d, pose, meta):
    if not meta.get("measurements") or not pose:
        return {}
    crop, mask = subject(im)
    if list(crop.size) != pose["size"]:
        raise ValueError("관절 좌표 범위 오류")
    px = np.asarray(crop.convert("RGB"), float)
    result = {}
    for side, m in meta["measurements"].items():
        if not m["reliable"]:
            continue
        pts = np.array(pose["joints"][side])
        u, e, w = pts[:3, :2]
        span = min(np.linalg.norm(u - e), np.linalg.norm(e - w))
        a = sections(px, mask, u, e, span, d)
        b = sections(px, mask, e, w, span, d)
        s, c, p, n = [np.concatenate(pair) for pair in zip(a, b)]

        def mean(arr, i, j):
            return round(float(np.mean(arr[i:j])), 3)

        # Require an extended run of skin after a contiguous run of fabric.
        # A crease, a wristwatch, or a solitary patch does not imply a hem.
        transitions = []
        for i in range(4, 31):
            left = c[i - 4 : i].mean()
            right = s[i : i + 5].mean()
            contrast = np.linalg.norm(
                np.median(p[i - 4 : i], axis=0) - np.median(p[i : i + 5], axis=0)
            )
            if left > 0.46 and right > 0.48 and contrast > 24:
                transitions.append((left + right, i))
        edge = int(max(transitions)[1]) if transitions else None
        gap = float(np.linalg.norm(pts[3, :2] - w)) / max(span, 1)
        good = bool(
            m["knuckles"]
            and gap < 0.23
            and m["confidence"] > 0.58
            and m["jitter"] < 0.13
            and m["palm"]["n"] >= 24
        )
        result[side] = dict(
            upper_skin=mean(s, 1, 8),
            upper_cloth=mean(c, 1, 9),
            elbow_cloth=mean(c, 11, 18),
            forearm=mean(s, 23, 32),
            fabric=mean(c, 19, 30),
            wrist_skin=mean(s, 32, 36),
            end_cloth=mean(c, 27, 33),
            edge=edge,
            valid=mean(n > 6, 0, 36),
            hand=good,
            wrist_gap=round(gap, 3),
            trim=to_hex(np.median(p[18:24], axis=0).astype(int)),
        )
    return result
