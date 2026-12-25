"""Create aligned synthetic reference/UV pairs without moving the group split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageColor

from src.data.front import composite
from src.data.skin_render import render_view
from src.inference.review import square
from src.training.preprocess import TRIGGER_PROMPT

PALETTE = {
    "black": "#16161c",
    "dark gray": "#393b41",
    "gray": "#838585",
    "silver": "#b7b9bf",
    "white": "#edece7",
    "blonde": "#e8cb83",
    "tan": "#c6a07d",
    "brown": "#81513c",
    "dark brown": "#452c23",
    "red": "#b53236",
    "dark red": "#6e2026",
    "orange": "#de762e",
    "yellow": "#edd14b",
    "green": "#43824a",
    "dark green": "#1b4935",
    "olive": "#76703a",
    "cyan": "#54ccce",
    "teal": "#237271",
    "blue": "#4469b0",
    "light blue": "#8ab6df",
    "navy": "#243050",
    "purple": "#754998",
    "lavender": "#b496d6",
    "pink": "#e79aaa",
    "magenta": "#ab387c",
}


def color(hex_code, hair=False):
    rgb = np.array(ImageColor.getrgb(hex_code))
    name = min(PALETTE, key=lambda k: np.square(rgb - ImageColor.getrgb(PALETTE[k])).sum())
    return "beige" if name == "blonde" and not hair else name


def prompt(row):
    tones = row["swatches"]

    def garment(options, default):
        return next((w for w in options if w in row["hints"]), default)

    top = garment(("hoodie", "jacket", "sweater", "coat", "dress", "shirt"), "top")
    leg = garment(("skirt", "jeans"), "pants")
    shoe = garment(("boots", "sneakers"), "shoes")
    hair = garment(("long hair", "short hair"), "hair")
    phrases = [
        TRIGGER_PROMPT,
        color(tones["hair_zone"], True) + " " + hair,
        color(tones["torso"]) + " " + top,
        color(tones["sleeves"]) + " sleeves",
        color(tones["lower"]) + " " + leg,
        color(tones["footwear"]) + " " + shoe,
    ]
    if "glasses" in row["hints"]:
        phrases.append("glasses")
    return ", ".join(phrases)


def prepare(data, metadata, out, count, valid, seed):
    if min(count, valid) < 1:
        raise ValueError("Both splits must contain examples")
    with metadata.open(encoding="utf-8-sig") as f:
        excluded = {json.loads(line)["sha256"] for line in f}
    with (data / "parts.jsonl").open(encoding="utf-8") as f:
        records = [(i, json.loads(s)) for i, s in enumerate(f)]
    with (data / "records.jsonl").open(encoding="utf-8") as f:
        source = [json.loads(s) for s in f]
    raw = np.memmap(data / "atlases.rgba", mode="r", dtype=np.uint8, shape=(len(source), 64, 64, 4))
    with np.load(data / "parts.npz", allow_pickle=False) as z:
        front = z["front"]
    if len(front) != len(records) or len(set(r["group"] for _, r in records)) != len(records):
        raise ValueError("Invalid group split")
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("reference", "skin"):
        (out / folder).mkdir()
    rng = random.Random(seed)
    counts = Counter()
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for split, total in (("train", count), ("valid", valid)):
            pool = [
                (i, r)
                for i, r in records
                if r["split"] == split and r["sha256"] and r["sha256"] not in excluded
            ]
            print(split, "eligible", len(pool))
            for j, (i, r) in enumerate(rng.sample(pool, total)):
                idx = r["source_index"]
                atlas = raw[idx]
                if (
                    source[idx]["license"] != "mit"
                    or r["sha256"] != source[idx]["sha256"]
                    or hashlib.sha256(atlas.tobytes()).hexdigest() != source[idx]["digest"]
                    or not np.array_equal(front[i], composite(atlas[None])[0])
                ):
                    raise ValueError("Mismatched atlas")
                key = f"{split}_{j:04d}"
                skin = Image.fromarray(atlas)
                rendered = render_view(skin, scale=12)
                ref = square(rendered).resize((224, 224), Image.Resampling.LANCZOS)
                ref.save(out / "reference" / (key + ".png"))
                skin.save(out / "skin" / (key + ".png"))
                entry = dict(
                    key=key, split=split, group=r["group"], sha256=r["sha256"], prompt=prompt(r)
                )
                f.write(json.dumps(entry) + "\n")
                counts[split] += 1
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("metadata", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=320)
    p.add_argument("--valid", type=int, default=24)
    p.add_argument("--seed", type=int, default=27)
    a = p.parse_args()
    prepare(a.data, a.metadata, a.out, a.count, a.valid, a.seed)
