"""End-user CLI: text prompt -> 64x64 Minecraft skin PNG (SDXL + PixelArt-XL pa_v2).

Production default since 2026-05-10: pa_v2 final (18K step, hybrid caption) + q32.
PixelArt-XL transfer 모델. pa_v1 대비 모든 면에서 명백한 도약:
  - 데이터 8K → 27.7K (rare category 16x 보강)
  - Hybrid caption (caption_short 합성 70% + caption_auto 30%)
  - cosine_with_restarts LR schedule (후반 학습 살림)
  - Loss 0.0404 → 0.0251 (38% 감소)
  - mecha/pirate/catboy/maid/demon 등 특수 컨셉 generalization 검증됨

학습 메모: pa_v2는 anime v2 generalization (5/5 특수 컨셉 모두 표현)에서
pa_v1 압도. Production 전환 결정 (2026-05-10).
다음 단계: NameMC 스크래핑으로 cat/fox/vampire 등 HF에 부족한 카테고리 보강 (Phase D-3+).

Examples:
    # Default: pa_v1 final + 32-color quantization
    python scripts/generate_skin_pa.py "anime samurai with red kimono and katana"

    # Different quantization
    python scripts/generate_skin_pa.py "knight in golden armor" --quantize 16

    # Multiple seeds
    python scripts/generate_skin_pa.py "wizard with purple robe" --seeds 0 42 1234

    # Specific intermediate checkpoint
    python scripts/generate_skin_pa.py "ninja" \\
        --lora checkpoints/sdxl_lora_pa_v1/step_9560/lora
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from src.data.skin_render import render_montage
from src.inference.generate_sdxl import generate_skin_sdxl, load_sdxl_pipeline
from src.inference.finish import audit, finish_skin


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prompt", help="text description of the desired skin")
    p.add_argument("--lora", type=Path,
                   default=Path(os.getenv("SKIN_LORA_DIR", "checkpoints/sdxl_lora_pa_v2/final")),
                   help="trained LoRA dir (default: pa_v2 final, current production)")
    p.add_argument("--base-model", default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--pixel-art-lora", default="nerijs/pixel-art-xl",
                   help="pixel-art LoRA fused into base before our LoRA")
    p.add_argument("--out", type=Path, default=Path("generated/skin.png"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="one or more seeds; saves <out>_seed<N>.png for each")
    p.add_argument("--steps", type=int, default=28,
                   help="diffusion steps (SDXL default 28)")
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--resolution", type=int, default=768,
                   help="generation resolution (SDXL native 768)")
    p.add_argument("--category", default=None,
                   help="optional category token to prepend (knight/wizard/...)")
    p.add_argument("--quantize", type=int, default=32,
                   help="quantize to N colors (0 to disable). Default 32.")
    p.add_argument("--no-quantize", action="store_true",
                   help="disable quantization (overrides --quantize)")
    p.add_argument("--symmetry", type=float, default=0.6,
                   help="symmetry post-processing strength (0.0=off, "
                        "0.5=subtle, 0.7=strong, 1.0=perfect). Mirrors face/body/limbs "
                        "to enforce the iconic Minecraft look. Default 0.6.")
    p.add_argument("--sampling", choices=["nearest", "median"], default="nearest")
    p.add_argument("--save-raw", action="store_true", help="Keep original RGB before decoding")
    p.add_argument("--no-preview", action="store_true",
                   help="skip saving an in-game preview montage")
    p.add_argument("--negative",
                   default="blurry, photo, realistic, smooth shading, anti-aliased",
                   help="negative prompt")
    p.add_argument("--reference", type=Path, default=None,
                   help="Optional reference image path. When provided, attaches "
                        "IP-Adapter-plus and uses the reference's style/color "
                        "to influence the output. Works well with anime "
                        "character art, animal photos, other skins.")
    p.add_argument("--reference-scale", type=float, default=0.6,
                   help="IP-Adapter strength (0.3=subtle, 0.6=balanced, 0.9=strong). "
                        "Default 0.6.")
    args = p.parse_args()

    n_colors = 0 if args.no_quantize else args.quantize
    use_ip_adapter = args.reference is not None

    print(f"Loading SDXL pipeline (lora={args.lora}, pixel-art={args.pixel_art_lora}"
          f"{', +IP-Adapter' if use_ip_adapter else ''})...")
    pipe = load_sdxl_pipeline(
        base_model=args.base_model,
        pixel_art_lora=args.pixel_art_lora,
        lora_dir=args.lora,
        enable_ip_adapter=use_ip_adapter,
        ip_adapter_scale=args.reference_scale,
        dtype=torch.bfloat16,
    )

    reference_img = None
    if use_ip_adapter:
        from PIL import Image
        if not args.reference.exists():
            raise FileNotFoundError(f"--reference: {args.reference} not found")
        reference_img = Image.open(args.reference).convert("RGB")
        # Resize so the longest side is ~768 — IP-Adapter is robust to any
        # reasonable size, but very large images waste compute.
        max_side = 768
        if max(reference_img.size) > max_side:
            ratio = max_side / max(reference_img.size)
            new_size = (int(reference_img.size[0] * ratio),
                         int(reference_img.size[1] * ratio))
            reference_img = reference_img.resize(new_size, Image.LANCZOS)
        print(f"  using reference: {args.reference.name} {reference_img.size} "
              f"(scale={args.reference_scale})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_stem = args.out.stem
    out_dir = args.out.parent

    for seed in args.seeds:
        print(f"  generating seed={seed} ...")
        suffix = f"_seed{seed}" if len(args.seeds) > 1 else ""
        raw_path = out_dir / f"{out_stem}{suffix}_raw.png" if args.save_raw else None
        skin = generate_skin_sdxl(
            pipe,
            args.prompt,
            seed=seed,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            resolution=args.resolution,
            category=args.category,
            negative_prompt=args.negative,
            reference_image=reference_img, sampling=args.sampling, raw_path=raw_path,
        )
        skin = finish_skin(skin, colors=n_colors, symmetry=args.symmetry)
        print("  audit:", audit(skin))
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
