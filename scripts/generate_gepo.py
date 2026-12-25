"""Generate from an offline Gepo bundle or upstream trainer."""

import argparse
import json
from pathlib import Path

from src.data.skin_render import render_montage
from src.inference.finish import audit, finish_skin
from src.inference.gepo import load_gepo


def sample(pipe, prompt, model, seed, directory, colors=0, guidance=5.0):
    variant = {"classic": "steve", "slim": "alex"}[model]
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"{model}_s{seed}"
    files = {k: stem.with_name(f"{stem.name}_{k}.png") for k in ("raw", "gepo", "skin", "preview")}
    info = stem.with_suffix(".json")
    if any(p.exists() for p in [*files.values(), info]):
        raise FileExistsError(f"Output exists for {stem}; use a new --out directory")
    raw, constrained, meta = pipe.sample(prompt, variant, seed, guidance_scale=guidance)
    final = finish_skin(constrained, model=model, colors=colors)
    meta.update(raw_audit=audit(raw, model), final_audit=audit(final, model))
    images = [raw, constrained, final, render_montage(final, model=model, scale=8)]
    for path, img in zip(files.values(), images, strict=True):
        img.save(path)
    info.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return files["skin"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model", choices=["classic", "slim"], default="classic")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--colors", type=int, default=0, choices=range(257), metavar="0..256")
    parser.add_argument("--out", type=Path, default=Path("generated/gepo"))
    parser.add_argument("--guidance", type=float, default=5.0)
    args = parser.parse_args()
    pipe = load_gepo(args.model_dir)
    for seed in args.seeds:
        print(sample(pipe, args.prompt, args.model, seed, args.out, args.colors, args.guidance))


if __name__ == "__main__":
    main()
