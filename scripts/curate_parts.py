"""Build local aligned 16x32 front views, pixel descriptions, and group-safe splits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np

from src.data.front import composite


def contrast(region):
    return np.mean(np.abs(np.diff(region, axis=2)).max(-1) > 30, axis=(1, 2))


def passing(front):
    # Proxy for a readable humanoid. Exclude blank blocks, heavy noise and highly
    # asymmetric eye bands. Deliberately conservative for this small experiment.
    x = front.astype(np.int16)
    face = x[:, :8, 4:12]
    eyes = face[:, 3:7]
    mirror = np.abs(eyes - eyes[:, :, ::-1]).mean(axis=(1, 2, 3))
    side = eyes[:, :, [1, 2, 5, 6]].mean(axis=-1)
    center = eyes[:, :, 3:5].mean(axis=(2, 3))
    eye_step = (center - side.min(axis=2)).max(1)
    head = contrast(face)
    coat = contrast(x[:, 8:20])
    legs = contrast(x[:, 20:, 4:12])
    return (
        (eye_step > 38)
        & (mirror < 38)
        & (head > 0.10)
        & (head < 0.64)
        & (coat > 0.035)
        & (coat < 0.55)
        & (legs > 0.015)
        & (legs < 0.52)
    )


def family(front):
    # Exact and mirrored matches, plus similar coarse silhouette and tone patterns,
    # share one split. Quantized edge signs limit leakage from minor recolors.
    lum = front.mean(axis=-1).reshape(16, 2, 8, 2).mean(axis=(1, 3))

    def sign(a):
        diff = np.diff(a, axis=1)
        return np.packbits(np.stack([diff > 18, diff < -18])).tobytes()

    return hashlib.sha256(min(sign(lum), sign(lum[:, ::-1]))).hexdigest()


def annotate(view, old):
    # Measured regions are phrased as swatches rather than guesses about identity.
    samples = {
        "hair_zone": view[:3, 5:11],
        "face_zone": view[5:8, 7:9],
        "torso": view[9:17, 4:12],
        "sleeves": view[8:16, [1, 2, 13, 14]],
        "lower": view[20:28, 4:12],
        "footwear": view[29:32, 4:12],
    }
    tags = {
        key: "#%02X%02X%02X" % tuple(np.median(value.reshape(-1, 3), axis=0).astype(int))
        for key, value in samples.items()
    }
    words = sorted(
        set(
            re.findall(
                r"\b(?:hoodie|jacket|sweater|shirt|coat|hat|beanie|cap|glasses|skirt|dress|pants|jeans|boots|sneakers|bangs|long hair|short hair)\b",
                old.lower(),
            )
        )
    )
    return tags, words, ", ".join([f"{k.replace('_', ' ')} {v}" for k, v in tags.items()] + words)


def curate(folder):
    records = [
        json.loads(s) for s in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    data = np.memmap(
        folder / "atlases.rgba", mode="r", dtype=np.uint8, shape=(len(records), 64, 64, 4)
    )
    seen = set()
    splits = Counter()
    images = []
    with (folder / "parts.jsonl").open("w", encoding="utf-8") as f:
        for i in range(0, len(records), 512):
            fronts = composite(data[i : i + 512])
            for j in np.flatnonzero(passing(fronts)):
                view = fronts[j]
                group = family(view)
                if group in seen:
                    continue
                seen.add(group)
                n = int(group[:8], 16) % 100
                split = "test" if n < 10 else "valid" if n < 20 else "train"
                splits[split] += 1
                row = records[i + j]
                tags, words, description = annotate(view, row["caption"])
                entry = dict(
                    group=group,
                    split=split,
                    source_index=row["index"],
                    sha256=row["sha256"],
                    swatches=tags,
                    hints=words,
                    caption=description,
                )
                f.write(json.dumps(entry) + "\n")
                images.append(view)
    if not images:
        raise ValueError("No eligible fronts")
    fronts = np.stack(images)
    np.savez_compressed(
        folder / "parts.npz",
        front=fronts,
        head=fronts[:, :8, 4:12],
        hair_zone=fronts[:, :3, 4:12],
        face_zone=fronts[:, 3:8, 4:12],
        coat=fronts[:, 8:20],
        legs=fronts[:, 20:, 4:12],
    )
    print(len(images), splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    curate(parser.parse_args().data)
