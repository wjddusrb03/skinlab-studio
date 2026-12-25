"""Inference-time knob sweep on pa_v2 to see if non-training fixes can
close the gap to commercial-quality skins.

Variables tested:
  - guidance scale (5 / 7 / 9 / 11)
  - inference steps (28 / 48)
  - negative prompt (default vs enhanced)

Output: a single grid with 3 prompts as rows, configurations as columns,
plus a side-by-side comparison thumbnail with the current production setting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from scripts._review_thumb import make_review_thumb
from src.data.skin_render import render_view
from src.inference.generate_sdxl import generate_skin_sdxl, load_sdxl_pipeline
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry

NEG_DEFAULT = "blurry, photo, realistic, smooth shading, anti-aliased"
NEG_ENHANCED = (NEG_DEFAULT + ", noise, random pixels, chaotic colors, "
                "gradient mess, muddy, washed out, low contrast")

PROMPTS = [
    ("maid girl", "anime maid girl with white apron and frilly headband"),
    ("catboy", "anime catboy with brown cat ears and orange hoodie"),
    ("pirate", "anime pirate captain with black eyepatch and tricorn hat"),
]


@dataclass
class Config:
    label: str
    guidance: float = 7.0
    steps: int = 28
    negative: str = NEG_DEFAULT


CONFIGS = [
    Config("prod (default)", guidance=7.0, steps=28, negative=NEG_DEFAULT),
    Config("guidance 9", guidance=9.0, steps=28, negative=NEG_DEFAULT),
    Config("guidance 11", guidance=11.0, steps=28, negative=NEG_DEFAULT),
    Config("steps 48", guidance=7.0, steps=48, negative=NEG_DEFAULT),
    Config("neg+", guidance=7.0, steps=28, negative=NEG_ENHANCED),
    Config("g9 + neg+", guidance=9.0, steps=28, negative=NEG_ENHANCED),
]

LORA = Path("checkpoints/sdxl_lora_pa_v2/final")
OUT_DIR = Path("eval/_pa_v2_knob_sweep")
SEED = 0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skins_dir = OUT_DIR / "skins"
    skins_dir.mkdir(exist_ok=True)

    print(f"loading pa_v2 pipe...")
    pipe = load_sdxl_pipeline(
        base_model="stabilityai/stable-diffusion-xl-base-1.0",
        pixel_art_lora="nerijs/pixel-art-xl",
        lora_dir=LORA,
        dtype=torch.bfloat16,
    )

    # data[prompt_idx][config_idx] = front-view preview
    data: list[list[Image.Image]] = [[] for _ in PROMPTS]
    for pi, (short, prompt) in enumerate(PROMPTS):
        print(f"\n[{pi}] {prompt}")
        for ci, cfg in enumerate(CONFIGS):
            print(f"  config[{ci}] {cfg.label}: g={cfg.guidance} steps={cfg.steps} "
                  f"neg={'enh' if cfg.negative is NEG_ENHANCED else 'def'}")
            skin = generate_skin_sdxl(
                pipe, prompt, seed=SEED,
                num_inference_steps=cfg.steps,
                guidance_scale=cfg.guidance,
                negative_prompt=cfg.negative,
            )
            skin = quantize_skin(skin, n_colors=32)
            skin = enforce_symmetry(skin, strength=0.6)
            skin.save(skins_dir / f"p{pi:02d}_c{ci}.png")
            data[pi].append(render_view(skin, "front", scale=10, with_outer=True,
                                          bg=(255, 255, 255, 255)))

    sample = data[0][0]
    cell_w, cell_h = sample.size
    label_w = 180
    header_h = 32
    grid_w = label_w + cell_w * len(CONFIGS)
    grid_h = header_h + cell_h * len(PROMPTS) + 4 * (len(PROMPTS) - 1)

    canvas = Image.new("RGBA", (grid_w, grid_h), (32, 32, 32, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_lbl = font_hdr

    # Column headers
    for ci, cfg in enumerate(CONFIGS):
        x = label_w + ci * cell_w + 6
        color = (180, 255, 180, 255) if ci == 0 else (220, 220, 220, 255)
        draw.text((x, 6), cfg.label, fill=color, font=font_hdr)

    # Rows
    for pi, (short, _) in enumerate(PROMPTS):
        y_top = header_h + pi * (cell_h + 4)
        draw.text((6, y_top + cell_h // 2 - 8), short,
                  fill=(220, 220, 220, 255), font=font_lbl)
        for ci in range(len(CONFIGS)):
            canvas.paste(data[pi][ci], (label_w + ci * cell_w, y_top))

    out = OUT_DIR / "sweep.png"
    canvas.save(out)
    print(f"\nwrote {out} ({canvas.size[0]}x{canvas.size[1]})")
    review = make_review_thumb(out)
    print(f"wrote {review}")


if __name__ == "__main__":
    main()
