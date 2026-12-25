"""Composite pa_v2 + pa_v4 LoRAs at inference and build a weight-sweep grid.

Hypothesis: pa_v2 carries good face quality, pa_v4 carries good clothing
structure. Combining them as weighted adapters may give the best of both
without further training.

Output: a grid where rows = (pa_v2 alone) + (pa_v4 alone) + N composite
weights, columns = prompts at fixed seed. Also writes the Claude-safe
review thumbnail.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from scripts._review_thumb import make_review_thumb
from src.data.skin_render import render_montage
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry
from src.training.preprocess import (
    TRIGGER_PROMPT,
    apply_uv_mask,
    downscale_from_inference,
)

PA_V2_LORA = Path("checkpoints/sdxl_lora_pa_v2/final")
PA_V4_LORA = Path("checkpoints/sdxl_lora_pa_v4/final")

# (label, pa_v2 weight, pa_v4 weight)
WEIGHT_ROWS = [
    ("pa_v2 only", 1.0, 0.0),
    ("pa_v4 only", 0.0, 1.0),
    ("v2:0.7 v4:0.4", 0.7, 0.4),
    ("v2:0.5 v4:0.5", 0.5, 0.5),
    ("v2:0.4 v4:0.7", 0.4, 0.7),
]


def build_pipe():
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        StableDiffusionXLPipeline,
    )
    from peft import PeftModel

    print("loading SDXL base + VAE + pixel-art LoRA fuse...")
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix",
                                         torch_dtype=torch.bfloat16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.bfloat16, vae=vae)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Pixel-art LoRA fused into base (same as training)
    pipe.load_lora_weights("nerijs/pixel-art-xl",
                            weight_name="pixel-art-xl.safetensors")
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()

    # Use PEFT directly: pa_v* LoRAs are saved in PEFT format (adapter_config.json),
    # which diffusers' load_lora_weights doesn't recognize properly. Wrap UNet in
    # PeftModel and load both adapters by name.
    print(f"wrapping unet with pa_v2 adapter from {PA_V2_LORA}...")
    pipe.unet = PeftModel.from_pretrained(pipe.unet, str(PA_V2_LORA / "unet"),
                                           adapter_name="pa_v2")
    print(f"loading pa_v4 adapter from {PA_V4_LORA}...")
    pipe.unet.load_adapter(str(PA_V4_LORA / "unet"), adapter_name="pa_v4")

    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def activate_combo(pipe, w_v2: float, w_v4: float, composite_name: str = "composite"):
    """Switch the unet's active adapter to the requested weighted combo."""
    # Recreate composite adapter for this combo
    if composite_name in pipe.unet.peft_config:
        pipe.unet.delete_adapter(composite_name)

    if w_v2 > 0 and w_v4 > 0:
        pipe.unet.add_weighted_adapter(
            adapters=["pa_v2", "pa_v4"],
            weights=[w_v2, w_v4],
            adapter_name=composite_name,
            combination_type="linear",
        )
        pipe.unet.set_adapter(composite_name)
    elif w_v2 > 0:
        pipe.unet.set_adapter("pa_v2")
    elif w_v4 > 0:
        pipe.unet.set_adapter("pa_v4")
    else:
        raise ValueError("at least one weight must be > 0")


def generate(pipe, prompt, *, seed: int, w_v2: float, w_v4: float,
             quantize: int = 32, symmetry: float = 0.6):
    activate_combo(pipe, w_v2, w_v4)

    full_prompt = ", ".join([TRIGGER_PROMPT, prompt])
    gen = torch.Generator(device=pipe.device).manual_seed(seed)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = pipe(
            full_prompt,
            negative_prompt="blurry, photo, realistic, smooth shading, anti-aliased",
            num_inference_steps=28, guidance_scale=7.0,
            height=768, width=768, generator=gen,
        ).images[0]
    skin = apply_uv_mask(downscale_from_inference(out))
    skin = quantize_skin(skin, n_colors=quantize)
    skin = enforce_symmetry(skin, strength=symmetry)
    return skin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-file", type=Path,
                    default=Path("eval/anime_prompts_v2.txt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=Path("eval/composite_v2_v4_sweep"))
    ap.add_argument("--scale", type=int, default=6)
    args = ap.parse_args()

    prompts = [l.strip() for l in args.prompts_file.read_text(encoding="utf-8")
               .splitlines() if l.strip() and not l.startswith("#")]
    print(f"prompts ({len(prompts)}):")
    for i, p in enumerate(prompts):
        print(f"  [{i}] {p}")

    args.out.mkdir(parents=True, exist_ok=True)
    pipe = build_pipe()

    # cells[row_idx][col_idx] = preview image
    cells: list[list[Image.Image]] = []
    for ri, (label, w_v2, w_v4) in enumerate(WEIGHT_ROWS):
        print(f"\n[row {ri}] {label} (w_v2={w_v2}, w_v4={w_v4})")
        row = []
        for pi, prompt in enumerate(prompts):
            print(f"  prompt#{pi}: {prompt[:50]}")
            skin = generate(pipe, prompt, seed=args.seed,
                           w_v2=w_v2, w_v4=w_v4)
            skin.save(args.out / f"r{ri}_p{pi}.png")
            preview = render_montage(skin, scale=args.scale, with_outer=True)
            row.append(preview)
        cells.append(row)

    # Build comparison grid: rows x cols
    cell_w, cell_h = cells[0][0].size
    label_w = 180
    header_h = 28
    rows = len(WEIGHT_ROWS)
    cols = len(prompts)
    grid_w = label_w + cell_w * cols
    grid_h = header_h + cell_h * rows
    canvas = Image.new("RGBA", (grid_w, grid_h), (32, 32, 32, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
        font_lbl = font

    # Column headers (truncated prompts)
    for ci, p in enumerate(prompts):
        x = label_w + ci * cell_w + 6
        short = p.replace("anime ", "").split(" with ")[0]
        draw.text((x, 6), short[:24], fill=(220, 220, 220, 255), font=font)

    # Rows
    for ri, (label, _w2, _w4) in enumerate(WEIGHT_ROWS):
        y_top = header_h + ri * cell_h
        is_pure = ri < 2
        color = (180, 255, 180, 255) if is_pure else (255, 220, 120, 255)
        draw.text((6, y_top + cell_h // 2 - 8), label,
                  fill=color, font=font_lbl)
        for ci in range(cols):
            canvas.paste(cells[ri][ci], (label_w + ci * cell_w, y_top))

    grid_path = args.out / "composite_grid.png"
    canvas.save(grid_path)
    print(f"\nwrote {grid_path} ({canvas.size[0]}x{canvas.size[1]})")
    review = make_review_thumb(grid_path)
    print(f"wrote {review} (Claude-safe thumbnail)")


if __name__ == "__main__":
    main()
