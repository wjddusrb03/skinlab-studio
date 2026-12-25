"""Apply color quantization to an existing eval/<tag>/ run and produce a new
eval/<tag>-q<N>/ directory with the same grid layout.

Reads eval/<tag>/skins/p??_s*.png, quantizes each to N colors, then rebuilds
grid_pixel.png + grid_montage.png + metrics.json + eval_card.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from src.data.skin_io import load_skin
from src.data.skin_render import render_montage
from src.inference.evaluate import metrics_dict
from src.inference.quantize import quantize_skin


def _load_font(size: int = 12):
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap(text: str, width: int) -> str:
    out: list[str] = []
    line = ""
    for word in text.split():
        if len(line) + len(word) + 1 > width and line:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return "\n".join(out)


def _build_grid(cells, rows, cols, cell_w, cell_h, row_labels, col_labels):
    margin = 8
    label_h = 24
    label_w = 220
    font = _load_font(12)
    title_font = _load_font(13)
    total_w = label_w + cols * (cell_w + margin) + margin
    total_h = label_h + rows * (cell_h + margin) + margin
    canvas = Image.new("RGBA", (total_w, total_h), (245, 245, 245, 255))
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
            cell = cells[idx]
            ox = x + (cell_w - cell.width) // 2
            oy = y + (cell_h - cell.height) // 2
            canvas.paste(cell, (ox, oy), cell if cell.mode == "RGBA" else None)
    for r, label in enumerate(row_labels):
        y = label_h + r * (cell_h + margin) + cell_h // 2
        draw.multiline_text(
            (margin, y), _wrap(label, 32),
            fill=(20, 20, 20, 255), anchor="lm", font=font,
        )
    return canvas


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True, help="Source eval dir, e.g. eval/v4")
    p.add_argument("--colors", type=int, default=32)
    p.add_argument("--tag-suffix", type=str, default=None,
                   help="Override output suffix; default '-q<N>'")
    p.add_argument("--pixel-scale", type=int, default=6)
    p.add_argument("--montage-scale", type=int, default=4)
    args = p.parse_args()

    src = args.src
    if not src.exists():
        raise SystemExit(f"source not found: {src}")
    src_meta = json.loads((src / "metrics.json").read_text(encoding="utf-8"))

    suffix = args.tag_suffix if args.tag_suffix else f"-q{args.colors}"
    dst = src.parent / (src.name + suffix)
    skins_dir = dst / "skins"
    previews_dir = dst / "previews"
    skins_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    prompts = src_meta["prompts"]
    seeds = src_meta["seeds"]

    cells_pixel: list[Image.Image] = []
    cells_montage: list[Image.Image] = []
    cell_metrics: list[dict] = []

    for cell in src_meta["cells"]:
        pidx = cell["prompt_idx"]
        seed = cell["seed"]
        src_skin_path = src / cell["skin"]
        skin = load_skin(src_skin_path)
        q = quantize_skin(skin, n_colors=args.colors)
        out_skin_path = skins_dir / f"p{pidx:02d}_s{seed}.png"
        q.save(out_skin_path)

        montage = render_montage(q, scale=args.montage_scale, with_outer=True)
        out_prev_path = previews_dir / f"p{pidx:02d}_s{seed}.png"
        montage.save(out_prev_path)

        cells_pixel.append(q.resize(
            (q.width * args.pixel_scale, q.height * args.pixel_scale), Image.NEAREST
        ))
        cells_montage.append(montage)
        cell_metrics.append({
            "prompt_idx": pidx,
            "seed": seed,
            "skin": str(out_skin_path.relative_to(dst)),
            "preview": str(out_prev_path.relative_to(dst)),
            "metrics": metrics_dict(q),
        })

    pixel_w = pixel_h = 64 * args.pixel_scale
    montage_w, montage_h = cells_montage[0].size
    seed_labels = [f"seed={s}" for s in seeds]
    prompt_labels = [f"[{i}] {prm}" for i, prm in enumerate(prompts)]

    grid_pixel = _build_grid(
        cells_pixel, len(prompts), len(seeds), pixel_w, pixel_h,
        prompt_labels, seed_labels,
    )
    grid_pixel.save(dst / "grid_pixel.png")

    grid_montage = _build_grid(
        cells_montage, len(prompts), len(seeds), montage_w, montage_h,
        prompt_labels, seed_labels,
    )
    grid_montage.save(dst / "grid_montage.png")

    keys = list(cell_metrics[0]["metrics"].keys())
    aggregates = {
        k: {
            "mean": mean(c["metrics"][k] for c in cell_metrics),
            "min": min(c["metrics"][k] for c in cell_metrics),
            "max": max(c["metrics"][k] for c in cell_metrics),
        }
        for k in keys
    }

    payload = {
        **{k: v for k, v in src_meta.items() if k not in ("cells", "aggregates")},
        "tag": dst.name,
        "post_quantize_colors": args.colors,
        "cells": cell_metrics,
        "aggregates": aggregates,
    }
    (dst / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    card = [
        f"# Eval card — {dst.name}",
        "",
        f"Source: `{src.name}` quantized to **{args.colors}** colors (median-cut, no dither)",
        "",
        "## Aggregate metrics",
        "| metric | mean | min | max |",
        "|--------|------|-----|-----|",
    ]
    for k, v in aggregates.items():
        card.append(f"| {k} | {v['mean']:.3f} | {v['min']:.3f} | {v['max']:.3f} |")
    (dst / "eval_card.md").write_text("\n".join(card), encoding="utf-8")

    print(f"wrote {dst / 'grid_pixel.png'}")
    print(f"wrote {dst / 'grid_montage.png'}")
    print(f"wrote {dst / 'metrics.json'}")


if __name__ == "__main__":
    main()
