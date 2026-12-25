"""Apply symmetry post-processing to an existing eval/<tag>/ directory.

Reads PNG skins from eval/<src>/skins/, applies symmetry, writes a new
eval/<src>-sym<strength>/ directory with new skins, previews, and a
grid_montage.png for visual comparison.

Usage:
    python scripts/postprocess_symmetry.py --src eval/pa_v2-final-anime --strength 0.7
    python scripts/postprocess_symmetry.py --src eval/pa_v2-final-anime --strength 1.0 \
        --parts head_front head_back arms legs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.data.skin_render import render_montage
from src.inference.symmetry import DEFAULT_PARTS, enforce_symmetry


def _read_eval_card(src: Path) -> dict | None:
    card = src / "eval_card.md"
    if not card.exists():
        return None
    # Just for sanity; we read prompt_idx + seed from skin filenames anyway.
    return {"path": str(card)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True,
                    help="source eval dir, e.g. eval/pa_v2-final-anime")
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--parts", nargs="+", default=None,
                    help="symmetry parts (default: full set). See symmetry.DEFAULT_PARTS.")
    ap.add_argument("--tag-suffix", default=None,
                    help="output tag suffix (default: -sym<strength>)")
    ap.add_argument("--pixel-scale", type=int, default=6)
    ap.add_argument("--montage-scale", type=int, default=4)
    args = ap.parse_args()

    src_dir: Path = args.src
    if not src_dir.exists():
        raise SystemExit(f"src not found: {src_dir}")

    skins_dir = src_dir / "skins"
    if not skins_dir.exists():
        raise SystemExit(f"missing skins/ subdir in {src_dir}")

    # Determine output dir
    suffix = args.tag_suffix or f"-sym{args.strength}".replace(".", "")
    out_dir = src_dir.parent / (src_dir.name + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_skins = out_dir / "skins"
    out_skins.mkdir(exist_ok=True)
    out_previews = out_dir / "previews"
    out_previews.mkdir(exist_ok=True)

    # Load metrics.json to get cell layout (rows=prompts, cols=seeds)
    metrics_path = src_dir / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(f"missing metrics.json in {src_dir}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    prompts = metrics["prompts"]
    seeds = metrics["seeds"]
    cells = metrics["cells"]

    print(f"Applying symmetry (strength={args.strength}) to {len(cells)} skins...")
    parts = tuple(args.parts) if args.parts else DEFAULT_PARTS
    print(f"  parts: {', '.join(parts)}")

    # Process each skin
    out_cells = []
    for cell in cells:
        prompt_idx = cell["prompt_idx"]
        seed = cell["seed"]
        in_path = skins_dir / f"p{prompt_idx:02d}_s{seed}.png"
        if not in_path.exists():
            # Fallback name patterns
            candidates = list(skins_dir.glob(f"*p{prompt_idx}*s{seed}*.png"))
            if not candidates:
                print(f"  [skip] no skin for prompt={prompt_idx} seed={seed}")
                continue
            in_path = candidates[0]
        skin = Image.open(in_path).convert("RGBA")
        sym = enforce_symmetry(skin, strength=args.strength, parts=parts)

        out_path = out_skins / in_path.name
        sym.save(out_path)
        # Also save a preview montage per skin
        try:
            preview = render_montage(sym, scale=8, with_outer=True)
            preview.save(out_previews / in_path.name)
        except Exception as e:
            print(f"  [warn] preview failed for {in_path.name}: {e}")

        out_cells.append({"prompt_idx": prompt_idx, "seed": seed,
                          "skin_path": str(out_path.relative_to(out_dir))})

    # Build a grid_montage.png by re-using render_montage result OR just by
    # tiling the existing per-skin previews via PIL.
    print(f"\nWrote {len(out_cells)} symmetrized skins to {out_skins}")
    print(f"Building grid_montage.png ...")

    # Simple tiling: rows × cols of the in-game preview
    if not out_cells:
        return
    # Get a sample preview to know cell size
    sample_preview = Image.open(out_previews / Path(out_cells[0]["skin_path"]).name)
    cell_w, cell_h = sample_preview.size
    cols = len(seeds)
    rows = len(prompts)

    # Add space for row labels (left margin)
    label_w = 200
    grid = Image.new("RGBA", (label_w + cell_w * cols, cell_h * rows), (255, 255, 255, 255))

    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(grid)

    for cell in out_cells:
        pi = cell["prompt_idx"]
        si = seeds.index(cell["seed"]) if cell["seed"] in seeds else 0
        skin_name = Path(cell["skin_path"]).name
        prev_path = out_previews / skin_name
        if not prev_path.exists():
            continue
        prev = Image.open(prev_path).convert("RGBA")
        x = label_w + si * cell_w
        y = pi * cell_h
        grid.paste(prev, (x, y))

    # Add row labels
    for pi, prompt in enumerate(prompts):
        text = f"[{pi}] {prompt}"
        # Wrap manually
        lines = []
        words = text.split()
        cur = ""
        for w in words:
            if len(cur) + len(w) + 1 <= 28:
                cur = (cur + " " + w).strip()
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        draw.multiline_text((4, pi * cell_h + 4), "\n".join(lines),
                            fill=(0, 0, 0, 255), font=font, spacing=2)

    # Add column labels (seeds) along the top of each column
    for si, seed in enumerate(seeds):
        x = label_w + si * cell_w + cell_w // 2 - 30
        draw.text((x, 0), f"seed={seed}", fill=(0, 0, 0, 255), font=font)

    grid_path = out_dir / "grid_montage.png"
    grid.save(grid_path)
    print(f"Wrote {grid_path}")


if __name__ == "__main__":
    main()
