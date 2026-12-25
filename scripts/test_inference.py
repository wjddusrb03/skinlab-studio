"""Run trained LoRA against a battery of held-out prompts and produce a grid.

Tests generalization to prompts NOT in the training eval set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from src.data.skin_render import render_montage
from src.inference.generate import generate_skin, load_pipeline


# Held-out test prompts covering different styles/themes
TEST_PROMPTS: list[tuple[str, str]] = [
    ("samurai", "samurai warrior with red armor and black helmet"),
    ("astronaut", "astronaut in white spacesuit with glass helmet"),
    ("pirate", "pirate captain with black coat and tricorn hat"),
    ("robot", "robot with metallic blue plating and glowing eyes"),
    ("viking", "viking warrior with horned helmet and brown fur cape"),
    ("witch", "witch with green skin, purple dress and pointed hat"),
    ("zombie", "zombie with torn clothes and pale green skin"),
    ("rainbow", "colorful rainbow character with bright pink hair"),
]


def build_grid(items: list[tuple[str, Image.Image, Image.Image, Image.Image]]) -> Image.Image:
    """Layout: each row = (label | raw 512 | skin texture 64 | T-pose preview)."""
    label_w = 140
    raw_size = 256
    tex_size = 128
    preview_h = 256
    pad = 8

    row_h = max(raw_size, preview_h, tex_size) + pad * 2
    cols = ["label", "raw512", "tex64", "preview"]
    col_widths = [label_w, raw_size, tex_size, raw_size]
    canvas_w = sum(col_widths) + pad * 5
    canvas_h = row_h * len(items) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for i, (label, raw, skin, preview) in enumerate(items):
        y = i * row_h + pad
        x = pad

        # Label
        draw.text((x, y + 16), label, fill=(20, 20, 20), font=font)
        x += label_w + pad

        # Raw 512 (resized)
        raw_thumb = raw.resize((raw_size, raw_size), Image.LANCZOS)
        canvas.paste(raw_thumb, (x, y))
        x += raw_size + pad

        # Texture 64 (scaled NEAREST)
        tex_scaled = skin.resize((tex_size, tex_size), Image.NEAREST)
        # composite over white so transparency reads
        bg = Image.new("RGB", (tex_size, tex_size), (220, 220, 220))
        bg.paste(tex_scaled, (0, 0), tex_scaled)
        canvas.paste(bg, (x, y))
        x += tex_size + pad

        # Preview
        prev_w, prev_h = preview.size
        prev_target_h = preview_h
        prev_target_w = int(prev_w * prev_target_h / prev_h)
        prev_thumb = preview.resize((prev_target_w, prev_target_h), Image.NEAREST)
        bg = Image.new("RGB", (prev_target_w, prev_target_h), (220, 220, 220))
        bg.paste(prev_thumb, (0, 0), prev_thumb)
        canvas.paste(bg, (x, y))

    return canvas


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", type=Path, default=Path("checkpoints/sd15_lora_v1/final"))
    p.add_argument("--base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--out", type=Path, default=Path("checkpoints/sd15_lora_v1/test_inference.png"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.0)
    args = p.parse_args()

    print(f"loading pipeline with LoRA from {args.lora}...")
    pipe = load_pipeline(args.base_model, args.lora, dtype=torch.bfloat16)

    items: list[tuple[str, Image.Image, Image.Image, Image.Image]] = []
    out_dir = args.out.parent / "test_inference_individual"
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, prompt in TEST_PROMPTS:
        print(f"  generating: [{label}] {prompt}")
        # Generate twice — once to keep raw 512, once already-processed
        from src.training.preprocess import (
            TRIGGER_PROMPT,
            apply_uv_mask,
            downscale_from_inference,
        )
        full_prompt = f"{TRIGGER_PROMPT}, {prompt}"
        generator = torch.Generator(device=pipe.device).manual_seed(args.seed)
        autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
        with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
            raw = pipe(
                full_prompt,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                height=512,
                width=512,
                generator=generator,
            ).images[0]
        skin = apply_uv_mask(downscale_from_inference(raw))
        preview = render_montage(skin, model="classic", scale=8, with_outer=True)

        # Save individual files
        skin.save(out_dir / f"{label}_skin.png")
        preview.save(out_dir / f"{label}_preview.png")
        raw.save(out_dir / f"{label}_raw.png")

        items.append((label, raw, skin, preview))

    grid = build_grid(items)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.out)
    print(f"\nwrote summary grid: {args.out}")
    print(f"individual outputs: {out_dir}")


if __name__ == "__main__":
    main()
