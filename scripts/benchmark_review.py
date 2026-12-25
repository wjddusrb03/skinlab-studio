"""Measure 12-way prompt retrieval on existing Blender captures. No training."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.compare_gepo import SETS
from src.inference.studio import read_pair
from src.inference.review import Reviewer, VIEW_WEIGHTS, inspect_pixels, decision


def main():
    root = Path("eval")
    files = sorted((root / "gepo2").glob("*_s*.json"))
    if not files:
        raise FileNotFoundError("Run the Blender comparison in docs/legacy.md first.")
    prompts = [json.loads(f.read_text(encoding="utf-8"))["prompt"] for f in files]
    choices = list(dict.fromkeys(prompts))
    expected = np.array([choices.index(p) for p in prompts])
    reviewer = Reviewer()
    result = {}
    for key, folder in SETS.items():
        pairs = [read_pair(root / "renders" / (key + "_" + path.stem)) for path in files]
        vec, text = reviewer.encode([im for pair in pairs for im in pair], choices)
        sims = vec.reshape(len(pairs), 2, -1) @ text.T
        scores = np.average(sims, axis=1, weights=VIEW_WEIGHTS)
        rows = []
        for i, path in enumerate(files):
            with Image.open(root / folder / path.with_suffix(".png").name) as skin:
                rows.append(
                    dict(
                        name=path.stem,
                        score=float(scores[i, expected[i]]),
                        predicted=choices[int(scores[i].argmax())],
                        wanted=prompts[i],
                        edges=inspect_pixels(skin, "classic"),
                    )
                )
        votes = []
        for prompt in choices:
            group = [row for row in rows if row["wanted"] == prompt]
            order = decision(group)
            votes.append(group[order[0]]["name"])
        hits = int((scores.argmax(-1) == expected).sum())
        result[key] = dict(hits=hits, total=len(rows), recommended=votes, rows=rows)
        print(key, hits, len(rows), len(choices))
    (root / "retrieval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
