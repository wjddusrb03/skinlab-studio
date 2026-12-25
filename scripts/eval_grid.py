"""Evaluation grid generator.

Runs a fixed set of prompts × seeds through a trained LoRA, then writes:
  - skins/<pidx>_<seed>.png         64x64 raw skin
  - previews/<pidx>_<seed>.png      flat in-game montage (front/back/left/right)
  - grid_pixel.png                  rows=prompts, cols=seeds, NEAREST upscaled 64x64
  - grid_montage.png                rows=prompts, cols=seeds, montage thumbnails
  - metrics.json                    per-cell heuristic metrics + aggregates
  - eval_card.md                    index table — used by humans/Claude to score the grid

Designed so each version of the model can be evaluated with `python scripts/eval_grid.py
--lora checkpoints/sd15_lora_v2/final --tag v2` and the outputs land in
`eval/v2/` for side-by-side comparison.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from PIL import Image, ImageDraw, ImageFont

from src.data.skin_render import render_montage
from src.inference.evaluate import metrics_dict
from src.inference.generate import generate_skin, load_pipeline
from src.inference.generate_sdxl import generate_skin_sdxl, load_sdxl_pipeline
from src.inference.generate_sd15_v4 import generate_skin_sd15_v4, load_sd15_v4_pipeline
from src.inference.generate_pixel import generate_skin_pixel, load_pixel_pipeline


DEFAULT_PROMPTS: tuple[str, ...] = (
    "a knight in shining silver armor with red cape",
    "a wizard with purple robe and tall pointed hat",
    "a cyberpunk ninja with neon green hair and black hoodie",
    "a casual character in blue jeans and white t-shirt",
    "a pirate captain with eyepatch and tricorn hat",
    "an astronaut in a white space suit with helmet",
    "a forest archer with green hood and brown leather armor",
    "a viking warrior with horned helmet and fur cloak",
)

DEFAULT_SEEDS: tuple[int, ...] = (0, 42, 1234, 9999)


@dataclass
class CellResult:
    prompt_idx: int
    seed: int
    skin_path: Path
    preview_path: Path
    metrics: dict


def _load_font(size: int = 12) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_grid(
    cells: list[Image.Image],
    rows: int,
    cols: int,
    cell_w: int,
    cell_h: int,
    *,
    row_labels: list[str],
    col_labels: list[str],
    bg: tuple[int, int, int, int] = (245, 245, 245, 255),
) -> Image.Image:
    margin = 8
    label_h = 24
    label_w = 220
    font = _load_font(12)
    title_font = _load_font(13)

    total_w = label_w + cols * (cell_w + margin) + margin
    total_h = label_h + rows * (cell_h + margin) + margin
    canvas = Image.new("RGBA", (total_w, total_h), bg)
    draw = ImageDraw.Draw(canvas)

    for c, label in enumerate(col_labels):
        x = label_w + c * (cell_w + margin) + cell_w // 2
        draw.text((x, margin), label, fill=(0, 0, 0, 255), anchor="mt", font=title_font)

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if idx >= len(cells):
                continue
            x = label_w + c * (cell_w + margin)
            y = label_h + r * (cell_h + margin)
            cell_img = cells[idx]
            ox = x + (cell_w - cell_img.width) // 2
            oy = y + (cell_h - cell_img.height) // 2
            canvas.paste(cell_img, (ox, oy), cell_img if cell_img.mode == "RGBA" else None)

    for r, label in enumerate(row_labels):
        y = label_h + r * (cell_h + margin) + cell_h // 2
        draw.multiline_text(
            (margin, y),
            _wrap(label, 32),
            fill=(20, 20, 20, 255),
            anchor="lm",
            font=font,
        )

    return canvas


def _wrap(text: str, width: int) -> str:
    out: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            if len(line) + len(word) + 1 > width and line:
                out.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        if line:
            out.append(line)
    return "\n".join(out)


def _nearest_upscale(skin: Image.Image, scale: int) -> Image.Image:
    return skin.resize((skin.width * scale, skin.height * scale), Image.NEAREST)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", type=Path, required=True, help="LoRA checkpoint dir")
    p.add_argument(
        "--model-type",
        choices=["sd15", "sdxl", "sd15-v4", "pixel"],
        default="sd15",
        help="Pipeline architecture; 'pixel' = from-scratch UNet, no VAE",
    )
    p.add_argument(
        "--base-model",
        default=None,
        help="Override base model (defaults: SD 1.5 / SDXL base 1.0)",
    )
    p.add_argument(
        "--pixel-art-lora",
        default="nerijs/pixel-art-xl",
        help="(SDXL only) pixel-art LoRA to fuse before our LoRA",
    )
    p.add_argument(
        "--no-pixel-art-lora",
        action="store_true",
        help="(SDXL only) skip pixel-art LoRA",
    )
    p.add_argument("--resolution", type=int, default=None,
                   help="Generation resolution; defaults to 512 (SD 1.5) or 768 (SDXL)")
    p.add_argument("--tag", required=True, help="Version tag, e.g. v2 — output goes to eval/<tag>/")
    p.add_argument("--out-root", type=Path, default=Path("eval"))
    p.add_argument("--steps", type=int, default=None,
                   help="Inference steps (default: 25 for SD 1.5, 28 for SDXL)")
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Seeds to use as the column axis",
    )
    p.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help="Optional file with one prompt per line; defaults to a built-in set",
    )
    p.add_argument("--pixel-scale", type=int, default=6, help="Nearest scale for pixel grid cells")
    p.add_argument("--montage-scale", type=int, default=4, help="Scale for montage cells")
    args = p.parse_args()

    if args.prompts_file is not None:
        prompts = [
            line.strip()
            for line in args.prompts_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    else:
        prompts = list(DEFAULT_PROMPTS)

    seeds = list(args.seeds)
    out_dir = args.out_root / args.tag
    skins_dir = out_dir / "skins"
    previews_dir = out_dir / "previews"
    skins_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    if args.model_type == "sdxl":
        base_model = args.base_model or "stabilityai/stable-diffusion-xl-base-1.0"
        steps = args.steps if args.steps is not None else 28
        resolution = args.resolution if args.resolution is not None else 768
        pixel_art_lora = None if args.no_pixel_art_lora else args.pixel_art_lora
        print(f"Loading SDXL pipeline (base={base_model}, lora={args.lora}, "
              f"pixel-art={pixel_art_lora})...")
        pipe = load_sdxl_pipeline(
            base_model=base_model,
            pixel_art_lora=pixel_art_lora,
            lora_dir=args.lora,
            dtype=torch.bfloat16,
        )
    elif args.model_type == "pixel":
        steps = args.steps if args.steps is not None else 50
        resolution = 64
        base_model = "pixel-diffusion-from-scratch"
        # --lora actually points at the trained UNet directory here
        print(f"Loading pixel diffusion (unet={args.lora})...")
        pipe = load_pixel_pipeline(unet_dir=args.lora, dtype=torch.bfloat16)
    elif args.model_type == "sd15-v4":
        base_model = args.base_model or "stable-diffusion-v1-5/stable-diffusion-v1-5"
        steps = args.steps if args.steps is not None else 25
        resolution = args.resolution if args.resolution is not None else 512
        # For SD 1.5 v4 we default the pixel-art LoRA to kohbanye/pixel-art-style
        # unless --pixel-art-lora override given (the SDXL one wouldn't apply).
        pa_default = "kohbanye/pixel-art-style"
        pa_override = (
            None if args.no_pixel_art_lora
            else (args.pixel_art_lora if args.pixel_art_lora != "nerijs/pixel-art-xl"
                  else pa_default)
        )
        print(f"Loading SD 1.5 v4 pipeline (base={base_model}, lora={args.lora}, "
              f"pixel-art={pa_override})...")
        pipe = load_sd15_v4_pipeline(
            base_model=base_model,
            pixel_art_lora=pa_override,
            lora_dir=args.lora,
            dtype=torch.bfloat16,
        )
    else:
        base_model = args.base_model or "stable-diffusion-v1-5/stable-diffusion-v1-5"
        steps = args.steps if args.steps is not None else 25
        resolution = args.resolution if args.resolution is not None else 512
        print(f"Loading SD 1.5 pipeline (base={base_model}, lora={args.lora})...")
        pipe = load_pipeline(base_model, args.lora, dtype=torch.bfloat16)

    pixel_cells: list[Image.Image] = []
    montage_cells: list[Image.Image] = []
    cell_results: list[CellResult] = []

    pixel_cell_w = pixel_cell_h = 64 * args.pixel_scale
    sample_montage = render_montage(
        Image.new("RGBA", (64, 64), (0, 0, 0, 0)),
        scale=args.montage_scale,
    )
    montage_cell_w, montage_cell_h = sample_montage.size

    total = len(prompts) * len(seeds)
    n = 0
    for pidx, prompt in enumerate(prompts):
        for seed in seeds:
            n += 1
            print(f"[{n}/{total}] prompt#{pidx} seed={seed}: {prompt[:50]}")
            if args.model_type == "sdxl":
                skin = generate_skin_sdxl(
                    pipe,
                    prompt,
                    seed=seed,
                    num_inference_steps=steps,
                    guidance_scale=args.guidance,
                    resolution=resolution,
                )
            elif args.model_type == "pixel":
                skin = generate_skin_pixel(
                    pipe,
                    prompt,
                    seed=seed,
                    num_inference_steps=steps,
                    guidance_scale=args.guidance,
                )
            elif args.model_type == "sd15-v4":
                skin = generate_skin_sd15_v4(
                    pipe,
                    prompt,
                    seed=seed,
                    num_inference_steps=steps,
                    guidance_scale=args.guidance,
                    resolution=resolution,
                )
            else:
                skin = generate_skin(
                    pipe,
                    prompt,
                    seed=seed,
                    num_inference_steps=steps,
                    guidance_scale=args.guidance,
                    resolution=resolution,
                )
            skin_path = skins_dir / f"p{pidx:02d}_s{seed}.png"
            skin.save(skin_path)
            preview = render_montage(skin, scale=args.montage_scale, with_outer=True)
            preview_path = previews_dir / f"p{pidx:02d}_s{seed}.png"
            preview.save(preview_path)

            pixel_cells.append(_nearest_upscale(skin, args.pixel_scale))
            montage_cells.append(preview)
            cell_results.append(
                CellResult(
                    prompt_idx=pidx,
                    seed=seed,
                    skin_path=skin_path,
                    preview_path=preview_path,
                    metrics=metrics_dict(skin),
                )
            )

    seed_labels = [f"seed={s}" for s in seeds]
    prompt_labels = [f"[{i}] {prompt}" for i, prompt in enumerate(prompts)]

    pixel_grid = _build_grid(
        pixel_cells,
        rows=len(prompts),
        cols=len(seeds),
        cell_w=pixel_cell_w,
        cell_h=pixel_cell_h,
        row_labels=prompt_labels,
        col_labels=seed_labels,
    )
    pixel_grid.save(out_dir / "grid_pixel.png")

    montage_grid = _build_grid(
        montage_cells,
        rows=len(prompts),
        cols=len(seeds),
        cell_w=montage_cell_w,
        cell_h=montage_cell_h,
        row_labels=prompt_labels,
        col_labels=seed_labels,
    )
    montage_grid.save(out_dir / "grid_montage.png")

    metric_keys = list(cell_results[0].metrics.keys())
    aggregates = {
        k: {
            "mean": mean(c.metrics[k] for c in cell_results),
            "min": min(c.metrics[k] for c in cell_results),
            "max": max(c.metrics[k] for c in cell_results),
        }
        for k in metric_keys
    }
    metrics_payload = {
        "tag": args.tag,
        "lora": str(args.lora),
        "base_model": base_model,
        "model_type": args.model_type,
        "steps": steps,
        "resolution": resolution,
        "guidance": args.guidance,
        "prompts": prompts,
        "seeds": seeds,
        "cells": [
            {
                "prompt_idx": c.prompt_idx,
                "seed": c.seed,
                "skin": str(c.skin_path.relative_to(out_dir)),
                "preview": str(c.preview_path.relative_to(out_dir)),
                "metrics": c.metrics,
            }
            for c in cell_results
        ],
        "aggregates": aggregates,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    card_lines = [
        f"# Eval card — {args.tag}",
        "",
        f"- LoRA: `{args.lora}`",
        f"- Base model: `{args.base_model}`",
        f"- Steps: {args.steps}, Guidance: {args.guidance}",
        f"- Seeds: {seeds}",
        "",
        "## Prompts (rows)",
        "",
        "| idx | prompt |",
        "|-----|--------|",
    ]
    for i, prompt in enumerate(prompts):
        card_lines.append(f"| {i} | {prompt} |")

    card_lines += [
        "",
        "## Aggregate metrics (lower chroma_residue / invalid_uv_paint = better; higher edge_sharpness usually better)",
        "",
        "| metric | mean | min | max |",
        "|--------|------|-----|-----|",
    ]
    for k, v in aggregates.items():
        card_lines.append(f"| {k} | {v['mean']:.3f} | {v['min']:.3f} | {v['max']:.3f} |")

    card_lines += [
        "",
        "## How to score this grid",
        "",
        "Open `grid_pixel.png` (raw 64x64) and `grid_montage.png` (in-game look).",
        "Each cell = one (prompt, seed). Score 1–5 on each axis:",
        "- pixel sharpness (no blur)",
        "- UV layout correctness (head/body/arms/legs in right place)",
        "- human proportions (looks like a Minecraft character)",
        "- prompt fidelity",
        "- color/detail richness",
        "- in-game wearability",
    ]

    (out_dir / "eval_card.md").write_text("\n".join(card_lines), encoding="utf-8")

    print()
    print(f"wrote {out_dir / 'grid_pixel.png'}")
    print(f"wrote {out_dir / 'grid_montage.png'}")
    print(f"wrote {out_dir / 'metrics.json'}")
    print(f"wrote {out_dir / 'eval_card.md'}")


if __name__ == "__main__":
    main()
