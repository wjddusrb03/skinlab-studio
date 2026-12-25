"""Matched-seed SDXL tests with the same prompts, reference image and rendering."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.finish import finish_skin, filter_shells
from src.inference.generate_sdxl import load_sdxl_pipeline, generate_skin_sdxl
from src.inference.reference import prepare, caption, layout, palette
from src.inference.reference_flow import evaluate
from src.inference.reference_style import tailored
from src.inference.review import Reviewer, square
from src.inference.studio import blender_job, read_pair
from src.inference.front_detail import refine
from src.models.paired_lora import merge_adapter, fingerprint, MODEL_PATH

SEEDS = (42, 43)
DEFAULTS = ("pa_v4", "paired_v27")
DISPLAY = ("previous", "paired", "restore", "texture")


def inputs(data, i):
    ref = Image.open(data / f"ref{i}.png").convert("RGBA")
    image = prepare(ref)
    info = json.loads((data / f"info{i}.json").read_text(encoding="utf-8"))
    parts, _ = layout(image, info["framing"])
    return ref, image, info, parts, palette(parts, info), caption(info)


def generate(data, work, base, count=6, adapter=MODEL_PATH):
    work.mkdir(parents=True, exist_ok=False)
    pipe = load_sdxl_pipeline(lora_dir=base, enable_ip_adapter=True, ip_adapter_scale=0.4)
    for method in DEFAULTS:
        if method == "paired_v27":
            merge_adapter(pipe.unet, adapter, fingerprint(base))
        for i in range(count):
            dest = work / str(i) / method
            dest.mkdir(parents=True)
            _, image, _, _, _, prompt = inputs(data, i)
            for j, seed in enumerate(SEEDS):
                raw = generate_skin_sdxl(pipe, prompt, seed=seed, reference_image=square(image))
                skin = finish_skin(filter_shells(raw, policy="auto"), colors=32, symmetry=0.6)
                skin.save(dest / f"{j}.png")
            print(method, i, prompt, flush=True)


def candidates(reviewer, run, source):
    ref, image, info, parts, colors, prompt = source
    skins = [Image.open(run / f"{j}.png").convert("RGBA") for j in range(len(SEEDS))]
    labels = [f"sdxl-{s}" for s in SEEDS]
    style, applied = tailored(skins[0], info, colors, parts)
    if applied:
        skins.append(style)
        labels.append("preset-" + "-".join(applied))
    step, pairs = evaluate(reviewer, run / "scores", skins, labels, prompt, image, parts, colors)
    scores = reviewer.score(pairs, prompt, ref)
    raw = [s["reference"] for s in scores[: len(SEEDS)]]
    top = step["order"][0]
    raw_top = next(i for i in step["order"] if i < len(SEEDS))
    return (
        dict(
            raw=raw,
            winner=labels[top],
            winner_score=scores[top]["reference"],
            no_style=labels[raw_top],
            no_style_score=raw[raw_top],
            step=step,
        ),
        skins[top],
        skins[raw_top],
    )


def summarize(rows):
    stats = {}
    for k in DEFAULTS:
        runs = [r[k] for r in rows]
        stats[k] = dict(
            mean_raw=float(np.mean([r["raw"] for r in runs])),
            selected=float(np.mean([r["winner_score"] for r in runs])),
            without_template=float(np.mean([r["no_style_score"] for r in runs])),
            template_wins=sum(r["winner"].startswith("preset") for r in runs),
        )
    diff = np.array([r["paired_v27"]["raw"] for r in rows]) - np.array(
        [r["pa_v4"]["raw"] for r in rows]
    )
    stats.update(
        seed_wins=int((diff > 0).sum()),
        n_pairs=diff.size,
        reference_wins=int((diff.mean(axis=1) > 0).sum()),
        n_references=len(rows),
        display={k: float(np.mean([r["scores"][k] for r in rows])) for k in DISPLAY},
    )
    return stats


def benchmark(data, work, out, count=6):
    out.mkdir(exist_ok=False, parents=True)
    reviewer = Reviewer()
    rows = []
    for i in range(count):
        dest = out / str(i)
        meshes = dest / "models"
        meshes.mkdir(parents=True)
        source = inputs(data, i)
        ref = source[0]
        ref.save(dest / "ref.png")
        row = dict(index=i, prompt=source[-1])
        for method in DEFAULTS:
            record, best, no_style = candidates(reviewer, work / str(i) / method, source)
            row[method] = record
            if method == "pa_v4":
                old = best
            else:
                best.save(dest / "with_style_option.png")
        # Show the existing workflow alongside three template-free versions.
        skins = dict(
            previous=old,
            paired=no_style,
            restore=refine(no_style),
            texture=refine(no_style, method="flow", seed=42),
        )
        for name, skin in skins.items():
            skin.save(dest / (name + ".png"))
            (meshes / (name + ".glb")).write_bytes(export_glb(skin, "classic"))
        blender_job(meshes, dest / "renders", batch=True, blend=True)
        pairs = [read_pair(dest / "renders" / k) for k in DISPLAY]
        scores = reviewer.score(pairs, source[-1], ref)
        row["scores"] = {k: s["reference"] for k, s in zip(DISPLAY, scores, strict=True)}
        rows.append(row)
        print("finished", i, row["scores"], flush=True)
    result = dict(seeds=SEEDS, ip_scale=0.4, summary=summarize(rows), rows=rows)
    (out / "scores.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--count", type=int, default=6)
    args = p.parse_args()
    if args.base is not None:
        import gc
        import torch

        generate(args.data, args.work, args.base, args.count)
        gc.collect()
        torch.cuda.empty_cache()
    benchmark(args.data, args.work, args.out, args.count)
