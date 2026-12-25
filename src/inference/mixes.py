"""Build the two missing region combinations without resampling a texture."""

import numpy as np

from src.inference.retouch import combine, region_mask, validate_skin


def mixes(coat, full, arm="classic"):
    for skin in (coat, full):
        validate_skin(skin, arm)
    coat, full = coat.convert("RGBA"), full.convert("RGBA")
    changed = np.any(np.asarray(coat) != np.asarray(full), axis=-1)
    masks = {k: region_mask(k, arm) for k in ("head", "legs")}
    if np.any(changed & ~(masks["head"] | masks["legs"])):
        raise ValueError("The two candidates must share their torso and arms")
    counts = {k: int(np.sum(changed & mask)) for k, mask in masks.items()}
    options = {"coat": coat}
    if all(counts.values()):
        for key in masks:
            options[key] = combine(coat, full, key, arm)
    if any(counts.values()):
        options["full"] = full
    return options, counts
