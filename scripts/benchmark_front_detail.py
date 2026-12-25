"""Compare frozen winners to two learned refinements on the same Blender views."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.front_detail import METHODS, refine
from src.inference.review import Reviewer, VIEW_WEIGHTS
from src.inference.studio import blender_job, read_pair


def benchmark(data, out, count=6, seed=42):
    if count < 1:
        raise ValueError("At least one reference required")
    out.mkdir(parents=True, exist_ok=False)
    reviewer = Reviewer()
    rows = []
    for i in range(count):
        source = data / f"old{i}"
        history = json.loads((source / "history.json").read_text(encoding="utf-8"))
        arm = history["arm"]
        baseline = Image.open(source / "skin.png").convert("RGBA")
        folder = out / str(i)
        meshes = folder / "models"
        meshes.mkdir(parents=True)
        ref = Image.open(data / f"ref{i}.png").convert("RGBA")
        ref.save(folder / "ref.png")
        skins = {"original": baseline}
        for method in METHODS:
            skins[method] = refine(
                baseline, arm, method=method, seed=seed, strength=0.6, protect_eyes=True
            )
        changed = {}
        for method, skin in skins.items():
            skin.save(folder / f"{method}.png")
            (meshes / f"{method}.glb").write_bytes(export_glb(skin, arm))
            if baseline.getchannel("A").tobytes() != skin.getchannel("A").tobytes():
                raise ValueError("Unexpected alpha change")
            changed[method] = int(np.any(np.asarray(skin) != np.asarray(baseline), axis=2).sum())
        blender_job(meshes, folder / "renders", batch=True, blend=True)
        images = [im for name in skins for im in read_pair(folder / "renders" / name)]
        vectors, _ = reviewer.encode([ref] + images, ["person"])
        views = (vectors[1:] @ vectors[0]).reshape(len(skins), 2)
        scores = dict(zip(skins, (views @ VIEW_WEIGHTS).tolist(), strict=True))
        first = history["steps"][0]
        rows.append(
            dict(
                index=i,
                arm=arm,
                first_choice=first["rows"][first["order"][0]]["method"],
                changed=changed,
                views=dict(zip(skins, views.tolist(), strict=True)),
                scores=scores,
            )
        )
        print(i, scores, flush=True)
    result = dict(
        seed=seed,
        strength=0.6,
        protect_eyes=True,
        view_weights=VIEW_WEIGHTS,
        mean={k: float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]},
        wins_vs_original={
            k: sum(r["scores"][k] > r["scores"]["original"] for r in rows) for k in METHODS
        },
        rows=rows,
    )
    (out / "scores.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["mean"], result["wins_vs_original"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    benchmark(args.data, args.out, args.count, args.seed)
