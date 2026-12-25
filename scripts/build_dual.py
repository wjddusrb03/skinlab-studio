"""Render all distinct head / leg combinations from a wardrobe benchmark."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.mixes import mixes
from src.inference.review import Reviewer
from src.inference.studio import blender_job, read_pair


def read_picks(data, identity, count):
    if data.get("version") != "2.8" or data.get("dataset") != identity:
        raise ValueError("Wrong comparison or dataset")
    groups = [g for g in data["groups"] if g["label"] == "옷과 얼굴 비교"]
    if len(groups) != 1:
        raise ValueError("Expected one wardrobe comparison")
    picked = {}
    for row in groups[0]["answers"]:
        i, key = row["index"], row["pick"]
        if (
            type(i) is not int
            or not 0 <= i < count
            or i in picked
            or key not in ("coat", "full", "selected", "tie")
        ):
            raise ValueError("Invalid 2.8 vote")
        picked[i] = key
    if len(picked) != count:
        raise ValueError("Incomplete vote set")
    return [picked[i] for i in range(count)]


def build(source, out, votes=None):
    raw = (source / "scores.json").read_bytes()
    identity = hashlib.sha256(raw).hexdigest()[:16]
    rows = json.loads(raw)["rows"]
    picks = (
        read_picks(json.loads(votes.read_text(encoding="utf-8-sig")), identity, len(rows))
        if votes
        else [None] * len(rows)
    )
    out.mkdir(parents=True, exist_ok=False)
    reviewer = Reviewer()
    results = []
    for i, row in enumerate(rows):
        assert row["index"] == i
        folder, dest = source / str(i), out / str(i)
        arm = row["profile"]["arm"]
        items, counts = mixes(Image.open(folder / "coat.png"), Image.open(folder / "full.png"), arm)
        if len(items) < 2:
            raise ValueError(f"Scene {i + 1} has no changes")
        models = dest / "models"
        models.mkdir(parents=True)
        shutil.copyfile(folder / "ref.png", dest / "ref.png")
        for key, skin in items.items():
            if key in ("coat", "full"):
                shutil.copyfile(folder / (key + ".png"), dest / (key + ".png"))
            else:
                skin.save(dest / (key + ".png"))
            (models / f"{key}.glb").write_bytes(export_glb(skin, arm))
        blender_job(models, dest / "renders", batch=True, blend=True)
        pairs = [read_pair(dest / "renders" / key) for key in items]
        scores = reviewer.score(pairs, "person", Image.open(dest / "ref.png").convert("RGBA"))
        values = {k: s["reference"] for k, s in zip(items, scores, strict=True)}
        result = dict(
            index=i,
            arm=arm,
            changes=counts,
            scores=values,
            previous=picks[i],
            previous_scores=row["scores"],
        )
        results.append(result)
        if picks[i] in ("coat", "full", "selected"):
            shutil.copyfile(folder / (picks[i] + ".png"), dest / "pick.png")
        print(i + 1, counts, values, flush=True)
    (out / "scores.json").write_text(
        json.dumps(dict(source=identity, rows=results), indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--votes", type=Path)
    args = p.parse_args()
    build(args.source, args.out, args.votes)
