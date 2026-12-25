"""Compare the v2.4 border rule to the current estimate on known front masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.compare_gepo import SETS
from src.data.skin_render import render_view
from src.inference.silhouette import silhouette


def previous(image):
    array = np.asarray(image, dtype=np.int16)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    bg = np.median(border, axis=0)
    if (np.abs(border - bg).max(axis=-1) < 28).mean() > 0.8:
        mask = np.abs(array - bg).max(axis=2) > 35
        if mask.mean() >= 0.025:
            return mask
    return np.ones(array.shape[:2], bool)


def examples(skin):
    view = render_view(skin, scale=4)
    y, x = np.indices((160, 160))
    truth = np.zeros_like(x, dtype=bool)
    truth[16:144, 48:112] = np.asarray(view.getchannel("A")) > 0
    for name, background in [
        ("white", np.full((160, 160, 3), 255)),
        ("gradient", np.stack((130 + 0.6 * x, 185 + 0.35 * y, 230 - 0.5 * x), axis=2)),
        (
            "specks",
            np.where(
                (((x - 19) ** 2 + (y - 26) ** 2 < 50) | ((x - 137) ** 2 + (y - 126) ** 2 < 40))[
                    :, :, None
                ],
                np.array([47, 83, 90]),
                np.array([243, 244, 250]),
            ),
        ),
    ]:
        scene = Image.fromarray(background.astype(np.uint8))
        scene.paste(view, (48, 16), view)
        yield name, scene, truth


def score(files):
    samples = {}
    for path in files:
        with Image.open(path) as im:
            for name, scene, truth in examples(im.convert("RGBA")):
                row = []
                for pred in (previous(scene), silhouette(scene)[1]):
                    row.append(float((truth & pred).sum() / (truth | pred).sum()))
                samples.setdefault(name, []).append(row)
    if not samples:
        raise FileNotFoundError("Generate the three matched capture sets first")
    return {
        key: dict(
            n=len(rows),
            old=float(np.mean(rows, axis=0)[0]),
            new=float(np.mean(rows, axis=0)[1]),
            wins=sum(b > a for a, b in rows),
            losses=sum(b < a for a, b in rows),
        )
        for key, rows in samples.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=Path, default=Path("eval"))
    root = parser.parse_args().eval
    files = [
        root / group / path.with_suffix(".png").name
        for group in SETS.values()
        for path in sorted((root / "gepo2").glob("*_s*.json"))
    ]
    print(json.dumps(score(files), indent=2))
