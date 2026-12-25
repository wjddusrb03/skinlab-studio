"""CLI: generate a Minecraft skin from a text prompt using a trained LoRA."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.skin_render import render_montage
from src.inference.generate import generate_skin, load_pipeline


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prompt", help="Description of the desired skin")
    p.add_argument("--lora", type=Path, required=True, help="Directory containing the LoRA")
    p.add_argument(
        "--base-model",
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
    )
    p.add_argument("--out", type=Path, default=Path("generated/skin.png"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--no-preview", action="store_true")
    args = p.parse_args()

    pipe = load_pipeline(args.base_model, args.lora, dtype=torch.bfloat16)
    skin = generate_skin(
        pipe,
        args.prompt,
        seed=args.seed,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    skin.save(args.out)
    print(f"saved skin: {args.out}")

    if not args.no_preview:
        preview = render_montage(skin, model="classic", scale=8, with_outer=True)
        preview_path = args.out.with_name(args.out.stem + "_preview.png")
        preview.save(preview_path)
        print(f"saved preview: {preview_path}")


if __name__ == "__main__":
    main()
