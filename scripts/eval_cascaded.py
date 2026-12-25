"""Evaluate v9 base + face-LoRA cascaded refinement.

Generates the same 8 prompts x 4 seeds grid as eval_grid.py, but each output
goes through the face refinement pass before saving + montage rendering.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from PIL import Image

from src.data.skin_render import render_montage
from src.inference.cascaded_face import _build_face_pipe, refine_face
from src.inference.evaluate import metrics_dict
from src.inference.generate_sd15_v4 import generate_skin_sd15_v4, load_sd15_v4_pipeline
from src.inference.quantize import quantize_skin


DEFAULT_PROMPTS = (
    "a knight in shining silver armor with red cape",
    "a wizard with purple robe and tall pointed hat",
    "a cyberpunk ninja with neon green hair and black hoodie",
    "a casual character in blue jeans and white t-shirt",
    "a pirate captain with eyepatch and tricorn hat",
    "an astronaut in a white space suit with helmet",
    "a forest archer with green hood and brown leather armor",
    "a viking warrior with horned helmet and fur cloak",
)
DEFAULT_SEEDS = (0, 42, 1234, 9999)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-lora", type=Path, required=True)
    p.add_argument("--face-lora", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out-root", type=Path, default=Path("eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--face-strength", type=float, default=0.55)
    p.add_argument("--quantize", type=int, default=32)
    args = p.parse_args()

    out = args.out_root / args.tag
    skins_dir = out / "skins"
    previews_dir = out / "previews"
    skins_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base pipeline (lora={args.base_lora})...")
    base_pipe = load_sd15_v4_pipeline(
        pixel_art_lora=None, lora_dir=args.base_lora, dtype=torch.bfloat16,
    )
    print(f"Loading face pipeline (lora={args.face_lora})...")
    face_pipe = _build_face_pipe(face_lora_dir=args.face_lora, dtype=torch.bfloat16)

    cells_meta: list[dict] = []
    for pidx, prompt in enumerate(DEFAULT_PROMPTS):
        for seed in args.seeds:
            print(f"  prompt#{pidx} seed={seed}: {prompt[:50]}")
            skin = generate_skin_sd15_v4(
                base_pipe, prompt, seed=seed,
                num_inference_steps=args.steps, guidance_scale=7.0, resolution=512,
            )
            # Cascaded face refinement
            refined = refine_face(
                skin, face_pipe,
                face_prompt=prompt, seed=seed,
                strength=args.face_strength, num_inference_steps=args.steps,
            )
            # Quantize
            if args.quantize > 0:
                refined = quantize_skin(refined, n_colors=args.quantize)

            skin_path = skins_dir / f"p{pidx:02d}_s{seed}.png"
            refined.save(skin_path)
            preview = render_montage(refined, scale=4, with_outer=True)
            preview.save(previews_dir / f"p{pidx:02d}_s{seed}.png")
            cells_meta.append({
                "prompt_idx": pidx, "seed": seed,
                "skin": str(skin_path.relative_to(out)),
                "metrics": metrics_dict(refined),
            })

    # Aggregate metrics
    keys = list(cells_meta[0]["metrics"].keys())
    aggregates = {
        k: {
            "mean": mean(c["metrics"][k] for c in cells_meta),
            "min": min(c["metrics"][k] for c in cells_meta),
            "max": max(c["metrics"][k] for c in cells_meta),
        }
        for k in keys
    }

    payload = {
        "tag": args.tag,
        "base_lora": str(args.base_lora),
        "face_lora": str(args.face_lora),
        "post_quantize_colors": args.quantize,
        "face_strength": args.face_strength,
        "model_type": "sd15-v4-cascaded",
        "prompts": list(DEFAULT_PROMPTS),
        "seeds": list(args.seeds),
        "cells": cells_meta,
        "aggregates": aggregates,
    }
    (out / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Build a simple montage grid using existing helper
    cells_imgs = [Image.open(out / "previews" / f"p{c['prompt_idx']:02d}_s{c['seed']}.png")
                  for c in cells_meta]
    cell_w = max(im.width for im in cells_imgs) + 4
    cell_h = max(im.height for im in cells_imgs) + 4
    cols = len(args.seeds)
    rows = len(DEFAULT_PROMPTS)
    grid = Image.new("RGBA", (cell_w * cols, cell_h * rows), (245, 245, 245, 255))
    for i, im in enumerate(cells_imgs):
        r = i // cols
        c = i % cols
        x = c * cell_w + (cell_w - im.width) // 2
        y = r * cell_h + (cell_h - im.height) // 2
        grid.paste(im, (x, y), im if im.mode == "RGBA" else None)
    grid.save(out / "grid_montage.png")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
