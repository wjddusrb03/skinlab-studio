"""Full-body coordinates for masked, single-person artwork. DWPose COCO-WholeBody."""

import numpy as np
from PIL import Image
from .pose55 import session


def skeleton(pic):
    """Fuse mirrored views, retaining toes, ankles and the weaker confidence."""
    w, h = pic.size
    scale = min(288 / w, 384 / h) / 1.18
    a, b = round(w * scale), round(h * scale)
    if min(a, b) < 12:
        return
    x, y = (288 - a) // 2, (384 - b) // 2
    frame = np.full((384, 288, 3), 255, np.float32)
    frame[y : y + b, x : x + a] = pic.convert("RGB").resize((a, b), Image.Resampling.BICUBIC)
    batch = (np.stack([frame, frame[:, ::-1]]) - [123.675, 116.28, 103.53]) / [
        58.395,
        57.12,
        57.375,
    ]
    sx, sy = session().run(
        None, {"input": np.ascontiguousarray(batch.transpose(0, 3, 1, 2), np.float32)}
    )
    xs, ys = sx.argmax(axis=2) / 2, sy.argmax(axis=2) / 2
    xs[1] = 287 - xs[1]
    coords = np.stack([(xs - x) * w / a, (ys - y) * h / b], axis=-1)
    conf = np.minimum(sx.max(axis=2), sy.max(axis=2)).clip(0.001)
    flip = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19]
    u, v = conf[0, :23], conf[1, flip]
    p, q = coords[0, :23], coords[1, flip]
    points = (p * u[:, None] + q * v[:, None]) / (u + v)[:, None]
    quality = np.minimum(u, v) * np.clip(1.2 - 8 * np.linalg.norm(p - q, axis=1) / h, 0, 1)
    return points, quality
