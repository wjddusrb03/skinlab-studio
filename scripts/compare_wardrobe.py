"""Replay chosen skins and compare the exact baseline against scoped variants."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.mixes import mixes
from src.inference.atelier import enhance
from src.inference.reference import prepare, parse
from src.inference.retouch import changes, validate_skin
from src.inference.review import Reviewer
from src.inference.studio import blender_job, read_pair
from src.inference.wardrobe import variants

KEYS = ("selected", "coat", "full")
V27 = ("previous", "paired", "restore", "texture")


def parse_choices(data, count):
    """A missing, tied or unrecorded choice must never turn into a training label."""
    if data.get("version") != "2.7":
        raise ValueError("Expected Skin Lab 2.7 votes")
    groups = [g for g in data["groups"] if g["label"] == "완성본"]
    if len(groups) != 1:
        raise ValueError("Missing comparison group")
    answers = groups[0]["answers"]
    result = {}
    for row in answers:
        i = row["index"]
        if type(i) is not int or not 0 <= i < count or row["pick"] not in V27 or i in result:
            raise ValueError("Expected one explicit, non-tied vote per scene")
        result[i] = row["pick"]
    if len(result) != count:
        raise ValueError("Incomplete votes")
    return [result[i] for i in range(count)]


def case(folder, ref, skin, info, arm="classic", *, blend=True, mix=False, detailed=False):
    validate_skin(skin, arm)
    prepared = prepare(ref)
    edited, profile = variants(skin, arm, prepared, info)
    if not edited:
        raise ValueError("지원되는 상의나 머리, 하의 설명을 확인하세요.")
    if "coat" in edited:
        profile["coat_pixels"] = changes(skin, edited["coat"], "coat", arm)
    meshes = folder / "models"
    meshes.mkdir(parents=True, exist_ok=False)
    if mix and "coat" in edited and "full" in edited:
        edited, profile["changes"] = mixes(edited["coat"], edited["full"], arm)
    items = {"selected": skin, **edited}
    if detailed:
        base = edited.get("full", edited.get("coat"))
        detail = enhance(base, arm, prepared, info, profile)
        if detail.tobytes() != base.convert("RGBA").tobytes():
            items["detail"] = detail
    for key, value in items.items():
        value.save(folder / (key + ".png"))
        (meshes / (key + ".glb")).write_bytes(export_glb(value, arm))
    blender_job(meshes, folder / "renders", batch=True, blend=blend)
    pairs = {k: read_pair(folder / "renders" / k) for k in items}
    profile.update(arm=arm, methods=list(items), description=info)
    (folder / "profile.json").write_text(
        json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return pairs, profile


def benchmark(source, out, votes=None, count=6):
    reviewer = Reviewer()
    picks = None
    if votes:
        data = json.loads(votes.read_text(encoding="utf-8-sig"))
        identity = hashlib.sha256((source / "benchmark" / "scores.json").read_bytes()).hexdigest()[
            :16
        ]
        if data.get("dataset", identity) != identity:
            raise ValueError("Wrong vote dataset")
        picks = parse_choices(data, count)
    rows = []
    out.mkdir(parents=True, exist_ok=False)
    for i in range(count):
        folder = out / str(i)
        if picks:
            key = picks[i]
            path = source / "benchmark" / str(i) / (key + ".png")
            info_file = source / f"fixed{i}.json"
        else:
            key = "baseline"
            path = source / f"old{i}" / "skin.png"
            info_file = source / f"info{i}.json"
        info = parse(info_file.read_text(encoding="utf-8"), manual=True)
        skin = Image.open(path).convert("RGBA")
        ref = Image.open(source / f"ref{i}.png").convert("RGBA")
        pairs, profile = case(folder, ref, skin, info, blend=bool(picks))
        ref.save(folder / "ref.png")
        if tuple(pairs) != KEYS:
            raise ValueError("This benchmark requires all three options")
        scored = reviewer.score(list(pairs.values()), "person", ref)
        scores = {k: v["reference"] for k, v in zip(KEYS, scored, strict=True)}
        rows.append(dict(index=i, choice=key, profile=profile, scores=scores))
        print(i + 1, key, profile["coat_pixels"], scores, flush=True)
    report = dict(
        rows=rows,
        mean={k: float(np.mean([r["scores"][k] for r in rows])) for k in KEYS},
        wins={k: sum(r["scores"][k] > r["scores"]["selected"] for r in rows) for k in KEYS[1:]},
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(report["mean"], report["wins"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--votes", type=Path)
    p.add_argument("--count", type=int, default=6)
    opt = p.parse_args()
    benchmark(opt.source, opt.output, opt.votes, opt.count)
