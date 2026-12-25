"""Quick prototype: compare 1-pass vs 2-pass refinement on a few prompts.

Generates side-by-side previews for a small prompt set to evaluate whether
img2img refinement adds detail (vs. degrading the result like pa_v3 self-distill).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from scripts._review_thumb import make_review_thumb
from src.data.skin_render import render_montage
from src.inference.generate_sdxl import (
    generate_skin_sdxl,
    load_sdxl_pipeline,
    refine_skin_img2img,
)
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry
from src.training.preprocess import downscale_from_inference, apply_uv_mask, TRIGGER_PROMPT

PROMPTS = [
    "anime catboy with brown cat ears and orange hoodie",
    "anime samurai warrior with red kimono and katana sword",
    "anime mecha pilot in white helmet and blue combat suit",
]

# Sweep strengths to find a sweet spot
STRENGTHS = [0.2, 0.3, 0.4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", type=Path,
                    default=Path("checkpoints/sdxl_lora_pa_v2/final"))
    ap.add_argument("--out", type=Path, default=Path("eval/2pass_test"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quantize", type=int, default=32)
    ap.add_argument("--symmetry", type=float, default=0.6)
    args = ap.parse_args()

    print(f"Loading SDXL pipeline (pa_v2)...")
    pipe = load_sdxl_pipeline(
        base_model="stabilityai/stable-diffusion-xl-base-1.0",
        pixel_art_lora="nerijs/pixel-art-xl",
        lora_dir=args.lora,
        dtype=torch.bfloat16,
    )

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # For each prompt: 1-pass (current production) + 2-pass for each strength
    for pi, prompt in enumerate(PROMPTS):
        print(f"\n[{pi}] {prompt}")

        # --- Pass 1: text2img (we need the 768 output to feed into img2img) ---
        # Replicate generate_skin_sdxl but keep the 768 intermediate
        full_prompt = ", ".join([TRIGGER_PROMPT, prompt])
        gen = torch.Generator(device=pipe.device).manual_seed(args.seed)
        autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
        with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
            out768 = pipe(
                full_prompt,
                negative_prompt="blurry, photo, realistic, smooth shading, anti-aliased",
                num_inference_steps=28,
                guidance_scale=7.0,
                height=768,
                width=768,
                generator=gen,
            ).images[0]

        # Standard finalization
        skin_1pass = downscale_from_inference(out768)
        skin_1pass = apply_uv_mask(skin_1pass)
        skin_1pass_q = quantize_skin(skin_1pass, n_colors=args.quantize)
        skin_1pass_qs = enforce_symmetry(skin_1pass_q, strength=args.symmetry)

        skin_1pass_qs.save(out_dir / f"p{pi}_1pass.png")
        render_montage(skin_1pass_qs, scale=8, with_outer=True).save(
            out_dir / f"p{pi}_1pass_preview.png"
        )
        print(f"  1-pass saved")

        # --- Pass 2: img2img refinement at multiple strengths ---
        for s in STRENGTHS:
            print(f"  refining strength={s}...")
            skin_2pass = refine_skin_img2img(
                pipe, prompt, out768,
                seed=args.seed + 1,  # different seed for refinement noise
                strength=s,
                num_inference_steps=28,
            )
            skin_2pass_q = quantize_skin(skin_2pass, n_colors=args.quantize)
            skin_2pass_qs = enforce_symmetry(skin_2pass_q, strength=args.symmetry)

            skin_2pass_qs.save(out_dir / f"p{pi}_2pass_s{int(s*10):02d}.png")
            render_montage(skin_2pass_qs, scale=8, with_outer=True).save(
                out_dir / f"p{pi}_2pass_s{int(s*10):02d}_preview.png"
            )

    # Build comparison grid: rows = prompts, cols = [1-pass, 2pass@0.2, 2pass@0.3, 2pass@0.4]
    print("\nBuilding comparison grid...")
    sample = Image.open(out_dir / "p0_1pass_preview.png").convert("RGBA")
    cell_w, cell_h = sample.size
    cols = 1 + len(STRENGTHS)
    rows = len(PROMPTS)
    label_w = 200
    grid = Image.new("RGBA", (label_w + cell_w * cols, cell_h * rows + 30),
                     (255, 255, 255, 255))
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(grid)

    headers = ["1-pass (current)"] + [f"2-pass strength={s}" for s in STRENGTHS]
    for ci, h in enumerate(headers):
        x = label_w + ci * cell_w + cell_w // 2 - 80
        draw.text((x, 5), h, fill=(0, 0, 0, 255), font=font)

    for pi, prompt in enumerate(PROMPTS):
        y_top = 30 + pi * cell_h
        # Row label (wrapped)
        words = prompt.split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 <= 26:
                cur = (cur + " " + w).strip()
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        draw.multiline_text((4, y_top + 8), "\n".join(lines),
                            fill=(0, 0, 0, 255), font=font, spacing=2)

        # 1-pass cell
        prev_1 = Image.open(out_dir / f"p{pi}_1pass_preview.png").convert("RGBA")
        grid.paste(prev_1, (label_w, y_top))
        # 2-pass cells
        for ci, s in enumerate(STRENGTHS):
            prev = Image.open(out_dir / f"p{pi}_2pass_s{int(s*10):02d}_preview.png").convert("RGBA")
            grid.paste(prev, (label_w + (ci + 1) * cell_w, y_top))

    grid_path = out_dir / "comparison_grid.png"
    grid.save(grid_path)
    review_path = make_review_thumb(grid_path)
    print(f"Wrote {grid_path}")
    print(f"Wrote {review_path} (Claude-safe thumbnail)")


if __name__ == "__main__":
    main()
