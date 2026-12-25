"""Color probes along articulated arms in COCO left/right coordinates."""

import numpy as np
from src.inference.details import rgb
from src.inference.reference import subject
from src.inference.wardrobe import to_hex


def sample(image, pose, design):
    if not pose:
        return {}
    crop, mask = subject(image)
    if list(crop.size) != pose["size"]:
        raise ValueError("관절 좌표와 원화 영역 불일치")
    pixels = np.asarray(crop.convert("RGB"), float)
    skin = np.asarray(rgb(design["skin"]), float)
    size = crop.height

    def disk(pt, r):
        x, y = pt
        x0, y0 = max(0, int(x - r)), max(0, int(y - r))
        x1, y1 = min(crop.width, int(x + r + 1)), min(crop.height, int(y + r + 1))
        if x0 >= x1 or y0 >= y1:
            return np.empty((0, 3))
        ys, xs = np.ogrid[y0:y1, x0:x1]
        use = mask[y0:y1, x0:x1] & ((xs - x) ** 2 + (ys - y) ** 2 <= r * r)
        return pixels[y0:y1, x0:x1][use]

    def stats(p):
        if len(p) < 3:
            return dict(n=0, skin=0.0, dark=0.0, light=0.0, ink=None)
        offset = (p - skin).mean(1).clip(-52, 22)
        dist = np.linalg.norm(p - skin - 0.82 * offset[:, None], axis=1)
        warm = (p[:, 0] >= p[:, 1]) & (p[:, 0] - p[:, 2] > 11) & (p[:, 1] > p[:, 2] - 9)
        bare = warm & (dist < 43)
        dark = (p.max(1) < 107) & ~bare
        light = (p.min(1) > 166) & (np.ptp(p, axis=1) < 29) & ~bare
        return dict(
            n=len(p),
            skin=round(float(bare.mean()), 3),
            dark=round(float(dark.mean()), 3),
            light=round(float(light.mean()), 3),
            ink=to_hex(np.median(p, axis=0).round().astype(int)),
        )

    result = {}
    for side, raw in pose["joints"].items():
        pts = np.asarray(raw)
        shoulder, elbow, wrist = pts[:3, :2]
        span = float(np.linalg.norm(elbow - wrist))
        length = float(np.linalg.norm(shoulder - elbow))
        radius = max(1.5, min(0.021 * size, 0.115 * span))
        # Average near the base and middle of each finger. Keep wristband
        # pixels outside the hand sample, even when the elbow is bent.
        joints = pts[[8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22]]
        keep = (joints[:, 2] > 0.16) & (joints[:, 3] < 0.25 * span)
        palm = stats(
            np.vstack([disk(p[:2], radius * 0.52) for p in joints[keep]]) if keep.any() else []
        )
        arm = [
            stats(disk(start + (end - start) * t, radius))
            for start, end, offsets in (
                (shoulder, elbow, [0.17, 0.34, 0.55, 0.79]),
                (elbow, wrist, [0.08, 0.29, 0.52, 0.72, 0.87, 0.97]),
            )
            for t in offsets
        ]
        hand = pts[3:]
        hand_quality = float(np.median(hand[5:, 2]))
        hand_shift = float(np.median(hand[5:, 3])) / max(span, 1)
        result[side] = dict(
            palm=palm,
            arm=arm,
            points=int(keep.sum()),
            confidence=round(hand_quality, 3),
            jitter=round(hand_shift, 3),
            wrist=round(float(pts[2, 2]), 3),
            reliable=bool(
                min(pts[:3, 2]) > 0.16
                and max(pts[:3, 3]) < 0.30 * max(span, length)
                and min(span, length) > 0.05 * size
                and max(span, length) < 0.31 * size
            ),
            knuckles=bool(
                keep.sum() >= 5
                and pts[2, 2] > 0.19
                and hand_shift < 0.22
                and 0.06 * size < span < 0.31 * size
                and np.linalg.norm(hand[0, :2] - wrist) < 0.35 * span
            ),
        )
    return result
