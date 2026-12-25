"""Self-distillation step 1: generate ~10K skins with v8, quantize, score, save.

Workflow:
  1. Build a diverse prompt pool by combining categories x colors x styles.
  2. Run v8 in batches of 8 (SD 1.5 + bf16 fits in 16GB) on each prompt with a
     few seeds.
  3. Apply 32-color quantization (the default we use for production).
  4. Compute metrics (color_quantization, edge_sharpness, opaque_ratio, etc.).
  5. Save to data/raw/synth_v9_bootstrap/<hash>.png + a per-record metadata
     line in data/synth_v9_bootstrap.jsonl.

The downstream filter script picks the best ~5K of these to use as v9 training
data, alongside the existing v7 rich 3K.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from src.data.skin_io import save_skin
from src.inference.evaluate import metrics_dict
from src.inference.generate_sd15_v4 import load_sd15_v4_pipeline
from src.inference.quantize import quantize_skin
from src.training.preprocess import (
    TRIGGER_PROMPT,
    apply_uv_mask,
    downscale_from_inference,
)


CATEGORIES = (
    "knight", "wizard", "ninja", "samurai", "pirate", "astronaut",
    "archer", "viking", "soldier", "robot", "cyberpunk", "demon",
    "angel", "zombie", "skeleton", "vampire", "royal", "chef",
    "witch", "warrior",
)

COLOR_THEMES = (
    "red and gold", "deep blue and silver", "emerald green and black",
    "purple and yellow", "orange and brown", "white and crimson",
    "neon green and black", "pastel pink and white", "navy and gray",
    "obsidian black with red trim", "ivory and gold", "sunset orange and pink",
    "forest green and tan", "cyber teal and magenta", "rose gold and cream",
    "midnight blue and white",
)

STYLE_DESCRIPTORS = (
    "in shining plate armor with detailed engravings",
    "wearing a flowing cloak and intricate emblem",
    "with high-tech visor and sleek body suit",
    "in tribal warrior outfit with painted markings",
    "casual modern outfit with hoodie and jeans",
    "elegant noble clothing with fur trim",
    "battle-hardened with scars and torn clothes",
    "futuristic uniform with glowing accents",
    "medieval mage robes with arcane symbols",
    "stealth assassin outfit with hood and mask",
    "royal regalia with crown and cape",
    "post-apocalyptic survivor with scavenged gear",
)


def build_prompt_pool(target: int = 600, seed: int = 42) -> list[tuple[str, str]]:
    """Returns list of (category, full_prompt) covering categories x colors x styles."""
    combos = list(itertools.product(CATEGORIES, COLOR_THEMES, STYLE_DESCRIPTORS))
    rng = random.Random(seed)
    rng.shuffle(combos)
    out: list[tuple[str, str]] = []
    for cat, color, style in combos[:target]:
        prompt = f"a {cat} {style}, {color}"
        out.append((cat, prompt))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", type=Path, default=Path("checkpoints/sd15_lora_v8/final"))
    p.add_argument("--out-dir", type=Path, default=Path("data/raw/synth_v9_bootstrap"))
    p.add_argument("--out-meta", type=Path, default=Path("data/synth_v9_bootstrap.jsonl"))
    p.add_argument("--target-prompts", type=int, default=500,
                   help="how many distinct prompts to draw from the pool")
    p.add_argument("--seeds-per-prompt", type=int, default=20,
                   help="number of seeds per prompt; total skins ~= prompts * seeds")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=20, help="inference steps (lower=faster)")
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--quantize", type=int, default=32)
    p.add_argument("--resolution", type=int, default=512)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading v8 pipeline (lora={args.lora})...")
    pipe = load_sd15_v4_pipeline(
        pixel_art_lora=None,
        lora_dir=args.lora,
        dtype=torch.bfloat16,
    )

    pool = build_prompt_pool(target=args.target_prompts)
    target_total = len(pool) * args.seeds_per_prompt
    print(f"Prompt pool: {len(pool)} prompts × {args.seeds_per_prompt} seeds "
          f"= ~{target_total} skins")

    # Build a flat (prompt, seed) work list
    work: list[tuple[int, str, str, int]] = []
    for pidx, (cat, prm) in enumerate(pool):
        for s in range(args.seeds_per_prompt):
            work.append((pidx, cat, prm, s))

    out_records: list[dict] = []
    t0 = time.time()
    n_done = 0

    for batch_start in range(0, len(work), args.batch_size):
        batch = work[batch_start: batch_start + args.batch_size]
        prompts = [f"{TRIGGER_PROMPT}, {cat}, {prm}" for _, cat, prm, _ in batch]
        seeds = [s for _, _, _, s in batch]
        # Use a single Generator with a list of seeds via list of generators
        generators = [
            torch.Generator(device=pipe.device).manual_seed(int(s) + 10000 * batch[0][0])
            for s in seeds
        ]
        autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
        with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
            results = pipe(
                prompts,
                negative_prompt=["blurry, photo, realistic, smooth shading"] * len(prompts),
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                height=args.resolution,
                width=args.resolution,
                generator=generators,
            ).images

        for (pidx, cat, prm, s), img in zip(batch, results):
            skin64 = downscale_from_inference(img)
            skin64 = apply_uv_mask(skin64)
            if args.quantize > 0:
                skin64 = quantize_skin(skin64, n_colors=args.quantize)

            # Hash by content + meta
            content_hash = hashlib.sha256(skin64.tobytes()).hexdigest()[:16]
            fname = f"{content_hash}.png"
            out_path = args.out_dir / fname
            try:
                save_skin(skin64, out_path)
            except Exception as e:
                print(f"skip save: {e}")
                continue

            m = metrics_dict(skin64)
            relpath = str(Path(args.out_dir.name) / fname)  # data/raw/<this>/<hash>.png
            # NOTE: ingest scripts expect relpath relative to data/raw/, so prefix with the
            # subdirectory name only.
            full_caption = f"a {cat} {prm.split(',')[0].lstrip('a ').strip()}"
            short_caption = f"{cat} {prm.split(',')[0].lstrip('a ').strip()}"
            rec = {
                "source": "self_bootstrap_v8",
                "source_id": content_hash,
                "source_url": None,
                "license": "self_generated",
                "scraped_date": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "relpath": relpath.replace("/", "\\"),
                "sha256": hashlib.sha256(open(out_path, "rb").read()).hexdigest(),
                "phash": content_hash,
                "model_type": "classic",
                "outer_layers": ["hat", "jacket"],  # v8 trained with face mask covering these
                "tags": [],
                "title": None,
                "author": None,
                "caption_auto": prm,
                "caption_short": short_caption,
                "category_v3": cat,
                "unique_colors": m["unique_colors"],
                "opaque_ratio": round(m["opaque_ratio"], 4),
                "edge_sharpness": round(m["edge_sharpness"], 3),
                "color_quantization": round(m["color_quantization"], 3),
                "synth_prompt": prm,
                "synth_seed": s,
            }
            out_records.append(rec)

        n_done += len(batch)
        if n_done % 200 < args.batch_size:
            elapsed = time.time() - t0
            rate = n_done / max(elapsed, 1)
            eta_sec = (len(work) - n_done) / max(rate, 0.001)
            print(f"  {n_done}/{len(work)}  rate={rate:.1f}/s  eta={eta_sec/60:.1f}min")

    # Write metadata jsonl
    args.out_meta.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_meta, "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nDone. Generated {len(out_records)} skins in {(time.time()-t0)/60:.1f}min")
    print(f"Saved metadata to {args.out_meta}")


if __name__ == "__main__":
    main()
