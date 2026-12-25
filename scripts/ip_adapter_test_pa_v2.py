"""Test SDXL IP-Adapter on pa_v2: text+reference image -> skin.

If this works well, it unlocks the "B scenario" workflow:
  user provides reference image (anime char, animal photo, another skin)
  + text prompt -> skin that adapts the reference style.

Test design:
  - 3 reference images (rendered front views of curated v16b skins)
  - 3 prompts (varied themes)
  - 3 IP-Adapter scales (0 = text-only baseline, 0.5, 0.8)
  - = 27 generations, ~13 min on RTX 5070 Ti

Output: grid with refs as row blocks, prompts/scales as inner sub-grid.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from scripts._review_thumb import make_review_thumb
from src.data.skin_io import load_skin
from src.data.skin_render import render_view
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry
from src.training.preprocess import (
    TRIGGER_PROMPT,
    apply_uv_mask,
    downscale_from_inference,
)

PROMPTS = [
    ("anime girl with red kimono", "anime girl with red kimono and black hair"),
    ("knight golden armor", "knight in golden plate armor with red cape"),
    ("pirate eyepatch", "pirate captain with black eyepatch and tricorn hat"),
]

SCALES = [0.0, 0.5, 0.8]  # 0 = text-only baseline
SEED = 0
OUT = Path("eval/_pa_v2_ip_adapter_plus_test")


def pick_references(n: int = 3) -> list[tuple[Path, str]]:
    """Sample N skins from v16b with diverse primary_category."""
    recs = []
    seen_cats = set()
    with open("data/metadata_v16b.jsonl", encoding="utf-8") as f:
        all_recs = [json.loads(l) for l in f]
    rng = random.Random(42)
    rng.shuffle(all_recs)
    # Prefer diverse categories
    for r in all_recs:
        cat = r.get("primary_category", "uncategorized")
        if cat in seen_cats or cat == "uncategorized":
            continue
        path = Path("data/raw") / r["relpath"].replace("\\", "/")
        if not path.exists():
            continue
        seen_cats.add(cat)
        recs.append((path, cat))
        if len(recs) >= n:
            break
    return recs


def build_pipe():
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        StableDiffusionXLPipeline,
    )
    from peft import PeftModel

    print("loading SDXL base + VAE + pixel-art LoRA fuse...")
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.bfloat16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.bfloat16, vae=vae)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Pixel-art LoRA fuse
    pipe.load_lora_weights("nerijs/pixel-art-xl",
                            weight_name="pixel-art-xl.safetensors")
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()

    # pa_v2 LoRA — load and IMMEDIATELY merge into base UNet so the unet stays
    # a regular UNet2DConditionModel (PeftModel wrapper breaks IP-Adapter image
    # embedding kwargs routing).
    peft_unet = PeftModel.from_pretrained(
        pipe.unet, "checkpoints/sdxl_lora_pa_v2/final/unet")
    pipe.unet = peft_unet.merge_and_unload()

    # SDXL IP-Adapter PLUS variant requires CLIP ViT-H/14 image encoder
    # (the default base encoder doesn't match). Load it explicitly.
    from transformers import CLIPVisionModelWithProjection
    print("loading CLIP ViT-H image encoder for IP-Adapter-plus...")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter", subfolder="models/image_encoder",
        torch_dtype=torch.bfloat16,
    )
    pipe.image_encoder = image_encoder
    print("loading SDXL IP-Adapter (plus variant)...")
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
    )

    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def prepare_reference(skin_path: Path, scale: int = 12) -> Image.Image:
    """Render a 768-ish reference image from a 64x64 skin file."""
    skin = load_skin(skin_path)
    front = render_view(skin, "front", scale=scale, with_outer=True,
                         bg=(255, 255, 255, 255))
    # Pad to square, ~768x768
    target = 768
    canvas = Image.new("RGB", (target, target), (255, 255, 255))
    x = (target - front.width) // 2
    y = (target - front.height) // 2
    canvas.paste(front.convert("RGB"), (x, y))
    return canvas


def generate(pipe, prompt: str, ref_img: Image.Image, scale: float,
             seed: int = SEED) -> Image.Image:
    # Once IP-Adapter is loaded, unet config requires image_embeds even when
    # scale=0. So always pass ip_adapter_image; scale=0 nullifies its effect.
    pipe.set_ip_adapter_scale(scale)
    full_prompt = ", ".join([TRIGGER_PROMPT, prompt])
    gen = torch.Generator(device=pipe.device).manual_seed(seed)
    kwargs = {
        "prompt": full_prompt,
        "negative_prompt": "blurry, photo, realistic, smooth shading, anti-aliased",
        "num_inference_steps": 28, "guidance_scale": 7.0,
        "height": 768, "width": 768, "generator": gen,
        "ip_adapter_image": ref_img,
    }
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = pipe(**kwargs).images[0]
    skin = apply_uv_mask(downscale_from_inference(out))
    skin = quantize_skin(skin, n_colors=32)
    skin = enforce_symmetry(skin, strength=0.6)
    return skin


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs_dir = OUT / "refs"
    refs_dir.mkdir(exist_ok=True)
    skins_dir = OUT / "skins"
    skins_dir.mkdir(exist_ok=True)

    refs = pick_references(3)
    print("references:")
    ref_imgs = []
    for ri, (path, cat) in enumerate(refs):
        print(f"  [{ri}] {cat}: {path.name}")
        img = prepare_reference(path)
        img.save(refs_dir / f"ref{ri}_{cat}.png")
        ref_imgs.append((cat, img))

    pipe = build_pipe()

    # data[ref_idx][prompt_idx][scale_idx] = front-view preview
    data: list[list[list[Image.Image]]] = [
        [[None for _ in SCALES] for _ in PROMPTS] for _ in ref_imgs
    ]
    total = len(ref_imgs) * len(PROMPTS) * len(SCALES)
    done = 0
    for ri, (cat, ref_img) in enumerate(ref_imgs):
        for pi, (short, prompt) in enumerate(PROMPTS):
            for si, scale in enumerate(SCALES):
                done += 1
                print(f"  [{done}/{total}] ref={cat} prompt={short} scale={scale}")
                skin = generate(pipe, prompt, ref_img, scale)
                skin.save(skins_dir / f"r{ri}_p{pi}_s{int(scale*10):02d}.png")
                data[ri][pi][si] = render_view(
                    skin, "front", scale=10, with_outer=True,
                    bg=(255, 255, 255, 255))

    # Build grid:
    # - Top of each ref block: the reference image (small thumbnail)
    # - 3 prompt rows × 3 scale cols
    # - 3 ref blocks stacked vertically
    sample = data[0][0][0]
    cell_w, cell_h = sample.size
    label_w = 200
    ref_thumb = 200  # ref image preview at top
    block_h = ref_thumb + cell_h * len(PROMPTS) + 30
    grid_w = label_w + cell_w * len(SCALES)
    grid_h = block_h * len(ref_imgs) + 10

    canvas = Image.new("RGBA", (grid_w, grid_h), (32, 32, 32, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 12)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_lbl = font_hdr

    for ri, (cat, ref_img) in enumerate(ref_imgs):
        block_top = ri * block_h
        # Header: scale labels
        for si, scale in enumerate(SCALES):
            label = "text-only" if scale == 0 else f"IP-Adapter {scale}"
            color = (180, 255, 180, 255) if scale == 0 else (255, 220, 120, 255)
            draw.text((label_w + si * cell_w + 6, block_top + 6), label,
                      fill=color, font=font_hdr)

        # Reference image thumbnail in label area
        ref_thumb_img = ref_img.copy()
        ref_thumb_img.thumbnail((label_w - 10, ref_thumb))
        canvas.paste(ref_thumb_img.convert("RGBA"), (5, block_top + 30))
        draw.text((5, block_top + 8), f"ref: {cat}",
                  fill=(220, 220, 220, 255), font=font_hdr)

        # 3 prompt rows
        for pi, (short, _) in enumerate(PROMPTS):
            y_top = block_top + 30 + pi * cell_h
            draw.text((5, y_top + ref_thumb + cell_h // 2 - 8 - 30), "",
                      fill=(220, 220, 220, 255), font=font_lbl)
            for si in range(len(SCALES)):
                canvas.paste(data[ri][pi][si],
                              (label_w + si * cell_w, y_top + ref_thumb // 2))

        # Prompt labels inside each block (to the left of each row)
        for pi, (short, _) in enumerate(PROMPTS):
            y_top = block_top + 30 + ref_thumb // 2 + pi * cell_h
            draw.text((label_w - 130, y_top + cell_h // 2 - 8),
                      short[:18], fill=(220, 220, 220, 255), font=font_lbl)

    out = OUT / "ip_adapter_grid.png"
    canvas.save(out)
    print(f"\nwrote {out} ({canvas.size[0]}x{canvas.size[1]})")
    review = make_review_thumb(out)
    print(f"wrote {review}")


if __name__ == "__main__":
    main()
