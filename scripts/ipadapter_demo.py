"""IP-Adapter sanity-check demo.

Runs a small reference-image-driven generation set to confirm the IP-Adapter
integration works. Uses a few synthetic gradient/color-block reference images
so it doesn't need internet downloads of sample art.

Output goes to eval/ipa-demo-<lora-tag>/ with:
  - skins/<i>.png        64x64 generated skins
  - previews/<i>.png     in-game montages
  - refs/<i>.png         the reference images used
  - grid.png             refs alongside generated skins for quick inspection
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.data.skin_render import render_montage
from src.inference.generate_with_reference import (
    generate_skin_with_reference,
    load_sd15_v4_pipeline_with_ipadapter,
)
from src.inference.quantize import quantize_skin


def _make_synthetic_ref(kind: str, size: int = 224) -> Image.Image:
    """Build small synthetic reference images so the demo is self-contained."""
    rng = np.random.default_rng(hash(kind) & 0xFFFFFFFF)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    if kind == "anime_pink":
        arr[:] = (250, 200, 220)
        arr[size // 4: size // 2, size // 3: 2 * size // 3] = (60, 60, 80)  # face dark
        arr[size // 8: size // 4, size // 4: 3 * size // 4] = (200, 80, 130)  # hair
    elif kind == "fox":
        arr[:] = (220, 100, 40)  # orange body
        arr[: size // 3, : size // 3] = (255, 240, 220)  # head light
        arr[size // 2:, size // 2:] = (40, 30, 25)  # darker tail/limb
    elif kind == "robot_blue":
        arr[:] = (40, 60, 120)
        arr[size // 4: 3 * size // 4, size // 4: 3 * size // 4] = (200, 220, 240)
        arr[size // 3: 2 * size // 3, size // 3: 2 * size // 3] = (255, 100, 50)  # eye
    elif kind == "frog":
        arr[:] = (60, 140, 70)
        arr[size // 4: 3 * size // 4, size // 4: 3 * size // 4] = (90, 180, 100)
        arr[size // 3: size // 2, size // 3: 2 * size // 3] = (255, 250, 240)
    else:
        arr[:] = (rng.integers(50, 200), rng.integers(50, 200), rng.integers(50, 200))
    return Image.fromarray(arr, mode="RGB")


REF_KINDS = [
    ("anime_pink", "anime girl"),
    ("fox", "fox spirit"),
    ("robot_blue", "blue robot"),
    ("frog", "frog character"),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out-root", type=Path, default=Path("eval"))
    p.add_argument("--quantize", type=int, default=32)
    p.add_argument("--ip-scale", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pixel-art-lora", action="store_true", default=True)
    args = p.parse_args()

    out = args.out_root / f"ipa-demo-{args.tag}"
    skins_dir = out / "skins"
    refs_dir = out / "refs"
    previews_dir = out / "previews"
    for d in (skins_dir, refs_dir, previews_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Loading pipeline + IP-Adapter (lora={args.lora})...")
    pipe = load_sd15_v4_pipeline_with_ipadapter(
        pixel_art_lora=None,
        lora_dir=args.lora,
        ip_adapter_scale=args.ip_scale,
        dtype=torch.bfloat16,
    )

    cells: list[tuple[Image.Image, Image.Image, str]] = []
    for i, (kind, prompt) in enumerate(REF_KINDS):
        ref = _make_synthetic_ref(kind)
        ref.save(refs_dir / f"{i:02d}_{kind}.png")
        print(f"  [{i}] generating from ref={kind}, prompt='{prompt}'")
        skin = generate_skin_with_reference(
            pipe, prompt, ref, seed=args.seed,
            num_inference_steps=25, guidance_scale=7.0, resolution=512,
        )
        if args.quantize > 0:
            skin = quantize_skin(skin, n_colors=args.quantize)
        skin.save(skins_dir / f"{i:02d}_{kind}.png")
        preview = render_montage(skin, scale=4, with_outer=True)
        preview.save(previews_dir / f"{i:02d}_{kind}.png")
        cells.append((ref, preview, prompt))

    # Build comparison grid: [ref | preview] per row
    margin = 8
    label_h = 24
    label_w = 200
    ref_w, ref_h = cells[0][0].size
    prev_w, prev_h = cells[0][1].size
    cell_w = max(ref_w, prev_w)
    cell_h = max(ref_h, prev_h)
    cols = 2
    rows = len(cells)
    total_w = label_w + cols * (cell_w + margin) + margin
    total_h = label_h + rows * (cell_h + margin) + margin
    canvas = Image.new("RGBA", (total_w, total_h), (245, 245, 245, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    for header_idx, header in enumerate(("reference", "generated")):
        x = label_w + header_idx * (cell_w + margin) + cell_w // 2
        draw.text((x, margin), header, fill=(0, 0, 0, 255), anchor="mt", font=font)

    for r, (ref, preview, prompt) in enumerate(cells):
        y = label_h + r * (cell_h + margin) + cell_h // 2
        draw.text((margin, y), prompt, fill=(20, 20, 20, 255), anchor="lm", font=font)
        rx = label_w
        canvas.paste(ref.convert("RGBA"), (rx + (cell_w - ref_w) // 2, y - ref_h // 2))
        px = label_w + (cell_w + margin)
        canvas.paste(preview, (px + (cell_w - prev_w) // 2, y - prev_h // 2), preview)

    canvas.save(out / "grid.png")
    print(f"\nwrote {out}/grid.png")


if __name__ == "__main__":
    main()
