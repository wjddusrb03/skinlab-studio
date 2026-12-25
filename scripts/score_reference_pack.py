"""Repeat image-only CLIP comparisons from a SkinLab 2.5 results archive."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.inference.review import Reviewer, VIEW_WEIGHTS


def score(pack, reviewer):
    result = []

    def load_image(name):
        with Image.open(io.BytesIO(pack.read(name))) as picture:
            return picture.convert("RGBA")

    roots = sorted(
        name.split("/")[0] for name in pack.namelist() if name.endswith("/reference.png")
    )
    if not roots:
        raise ValueError("Expected a comparison archive containing reference images")
    for root in roots:
        images = [load_image(f"{root}/reference.png")]
        for variant in ("old", "classic", "slim"):
            for side in ("front", "back"):
                images.append(load_image(f"{root}/{variant}/project/{side}.png"))
        vectors, _ = reviewer.encode(images, ["person"])
        row = (vectors[1:] @ vectors[0]).reshape(-1, 2) @ np.asarray(VIEW_WEIGHTS)
        result.append(row.tolist())
    return dict(
        columns=["v2.4 Classic", "v2.5 Classic", "v2.5 Slim"],
        rows=result,
        mean=np.mean(result, axis=0).tolist(),
        classic_wins=sum(b > a for a, b, _ in result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pack", type=Path)
    args = p.parse_args()
    with ZipFile(args.pack) as pack:
        print(json.dumps(score(pack, Reviewer()), indent=2))
