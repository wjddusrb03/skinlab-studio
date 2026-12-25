"""Classic front projection shared by training and inference."""

import numpy as np
from src.data.skin_format import get_body_parts

# Masks are stored separately so training never sees unused UV pixels.
FRONT = (
    ("head", "hat", 4, 0),
    ("body", "jacket", 4, 8),
    ("right_arm", "right_sleeve", 0, 8),
    ("left_arm", "left_sleeve", 12, 8),
    ("right_leg", "right_pants", 4, 20),
    ("left_leg", "left_pants", 8, 20),
)


def composite(batch):
    parts = get_body_parts()
    out = np.zeros((len(batch), 32, 16, 3), np.uint8)
    for name, layer, x, y in FRONT:

        def tile(k):
            left, t, r, b = parts[k].front
            return batch[:, t:b, left:r].astype(np.float32)

        base, over = tile(name), tile(layer)
        alpha = over[:, :, :, 3:] / 255.0
        h, w = base.shape[1:3]
        out[:, y : y + h, x : x + w] = np.rint(
            base[:, :, :, :3] * (1 - alpha) + over[:, :, :, :3] * alpha
        )
    return out
