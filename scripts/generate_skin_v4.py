"""End-user CLI: text prompt -> 64x64 Minecraft skin PNG (with quantization).

Defaults to the v4 SD 1.5 LoRA pipeline + 32-color median-cut quantization,
which produced the most visually consistent results in our experiments.

Examples:
    # Default: v4 LoRA, no pixel-art LoRA fuse, 32-color quantization
    python scripts/generate_skin_v4.py "a knight in red armor with golden trim"

    # Different LoRA + 16-color quantization
    python scripts/generate_skin_v4.py "a wizard" \\
        --lora checkpoints/sd15_lora_v5/final --quantize 16

    # Skip quantization (raw output)
    python scripts/generate_skin_v4.py "a ninja" --no-quantize

    # Multiple seeds at once
    python scripts/generate_skin_v4.py "a pirate" --seeds 0 42 1234
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from PIL import Image as PILImage

from src.data.skin_render import render_montage
from src.inference.generate_sd15_v4 import generate_skin_sd15_v4, load_sd15_v4_pipeline
from src.inference.generate_with_reference import (
    generate_skin_with_reference,
    load_sd15_v4_pipeline_with_ipadapter,
)
from src.inference.quantize import quantize_skin


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prompt", help="text description of the desired skin")
    p.add_argument("--lora", type=Path, default=Path("checkpoints/sd15_lora_v9/final"),
                   help="directory containing the trained LoRA (default: v9, the best so far)")
    p.add_argument("--base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--pixel-art-lora", default=None,
                   help="optional pixel-art LoRA to fuse into base before our LoRA")
    p.add_argument("--out", type=Path, default=Path("generated/skin.png"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="one or more seeds; saves <out>_seed<N>.png for each")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--category", default=None,
                   help="optional category token to prepend (knight/wizard/...)")
    p.add_argument("--quantize", type=int, default=32,
                   help="quantize to N colors (0 to disable). Default 32.")
    p.add_argument("--no-quantize", action="store_true",
                   help="disable quantization (overrides --quantize)")
    p.add_argument("--no-preview", action="store_true",
                   help="skip saving an in-game preview montage")
    p.add_argument("--negative",
                   default="blurry, photo, realistic, smooth shading, anti-aliased",
                   help="negative prompt")
    p.add_argument("--reference", type=Path, default=None,
                   help="path to a reference image (anime/animal/anything); uses IP-Adapter")
    p.add_argument("--reference-scale", type=float, default=0.6,
                   help="IP-Adapter scale (0.3=subtle .. 0.8=strong); only with --reference")
    args = p.parse_args()

    n_colors = 0 if args.no_quantize else args.quantize

    use_reference = args.reference is not None
    if use_reference:
        print(f"Loading pipeline with IP-Adapter "
              f"(lora={args.lora}, ref={args.reference}, scale={args.reference_scale})...")
        pipe = load_sd15_v4_pipeline_with_ipadapter(
            base_model=args.base_model,
            pixel_art_lora=args.pixel_art_lora,
            lora_dir=args.lora,
            ip_adapter_scale=args.reference_scale,
            dtype=torch.bfloat16,
        )
        ref_img = PILImage.open(args.reference).convert("RGB")
    else:
        print(f"Loading pipeline (lora={args.lora}, pixel-art={args.pixel_art_lora})...")
        pipe = load_sd15_v4_pipeline(
            base_model=args.base_model,
            pixel_art_lora=args.pixel_art_lora,
            lora_dir=args.lora,
            dtype=torch.bfloat16,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_stem = args.out.stem
    out_dir = args.out.parent

    for seed in args.seeds:
        print(f"  generating seed={seed} ...")
        if use_reference:
            skin = generate_skin_with_reference(
                pipe,
                args.prompt,
                ref_img,
                seed=seed,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                resolution=args.resolution,
                category=args.category,
                negative_prompt=args.negative,
            )
        else:
            skin = generate_skin_sd15_v4(
                pipe,
                args.prompt,
                seed=seed,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                resolution=args.resolution,
                category=args.category,
                negative_prompt=args.negative,
            )
        if n_colors > 0:
            skin = quantize_skin(skin, n_colors=n_colors)

        suffix = f"_seed{seed}" if len(args.seeds) > 1 else ""
        skin_path = out_dir / f"{out_stem}{suffix}.png"
        skin.save(skin_path)
        print(f"  -> {skin_path}")

        if not args.no_preview:
            preview = render_montage(skin, scale=8, with_outer=True)
            preview_path = out_dir / f"{out_stem}{suffix}_preview.png"
            preview.save(preview_path)
            print(f"  -> {preview_path}")


if __name__ == "__main__":
    main()
