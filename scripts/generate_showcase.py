"""Generate showcase example skins for all curated prompts.

For each prompt:
  - generates 1 skin with pa_v2 default settings
  - saves raw 64x64 and in-game preview PNG
  - puts everything under examples/showcase_skins/

Also builds a contact-sheet montage of all results for quick browsing.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from scripts._review_thumb import make_review_thumb
from src.data.skin_render import render_montage
from src.inference.generate_sdxl import generate_skin_sdxl, load_sdxl_pipeline
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry

# (category, prompt) — order matters for filename numbering
PROMPTS: list[tuple[str, str]] = [
    # Fantasy / Combat
    ("fantasy", "knight in red plate armor with golden trim"),
    ("fantasy", "paladin in silver armor with blue cape"),
    ("fantasy", "dark wizard with purple robe and pointed hat"),
    ("fantasy", "fire mage with red robe and flame staff"),
    ("fantasy", "viking warrior with horned helmet and fur cloak"),
    ("fantasy", "samurai with red kimono and black armor"),
    ("fantasy", "archer in green hood with leather gear"),
    ("fantasy", "ninja in black hood with red mask"),
    # Anime / Cute
    ("anime", "anime girl with pink hair and white dress"),
    ("anime", "anime catgirl with brown ears and orange sweater"),
    ("anime", "anime schoolgirl with blue uniform and black skirt"),
    ("anime", "anime maid with white apron and black dress"),
    ("anime", "anime boy with blue hair and red jacket"),
    ("anime", "demon girl with red horns and dark dress"),
    ("anime", "fairy with purple wings and green dress"),
    ("anime", "witch with black hat and starry cloak"),
    # Adventure / Roles
    ("roles", "pirate captain with black hat and red coat"),
    ("roles", "astronaut in white suit with gold visor"),
    ("roles", "cyberpunk hacker with neon green hoodie"),
    ("roles", "mecha pilot in white helmet and blue suit"),
    ("roles", "cowboy with brown hat and tan duster"),
    ("roles", "chef with white uniform and tall hat"),
    ("roles", "detective in gray trenchcoat and fedora"),
    ("roles", "spy in black suit with sunglasses"),
    # Stylized / Iconic
    ("iconic", "zombie in torn green shirt and gray pants"),
    ("iconic", "skeleton in dark robe with bone armor"),
    ("iconic", "vampire in red cape and black tuxedo"),
    ("iconic", "angel with white wings and golden halo"),
    ("iconic", "devil with red skin and black horns"),
    ("iconic", "robot with silver armor and blue lights"),
    # Animal / Mob
    ("animal", "brown bear with white belly"),
    ("animal", "panda in black and white fur"),
    ("animal", "red fox with white tail"),
    ("animal", "arctic wolf with gray fur"),
    # Quick color studies
    ("study", "pink hoodie casual girl"),
    ("study", "green and gold elf"),
    ("study", "purple and silver wizard"),
    ("study", "blue and white astronaut"),
]

OUT_DIR = Path("examples/showcase_skins")
SEED = 0


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:48]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skins_dir = OUT_DIR / "skins"
    skins_dir.mkdir(exist_ok=True)
    previews_dir = OUT_DIR / "previews"
    previews_dir.mkdir(exist_ok=True)

    print(f"loading pa_v2 pipeline...")
    pipe = load_sdxl_pipeline(
        lora_dir="checkpoints/sdxl_lora_pa_v2/final",
        dtype=torch.bfloat16,
    )
    print(f"pipeline ready. generating {len(PROMPTS)} skins...")

    results: list[tuple[int, str, str, Image.Image]] = []  # (idx, cat, prompt, preview)
    t0 = time.time()
    for i, (cat, prompt) in enumerate(PROMPTS, start=1):
        slug = _slug(prompt)
        elapsed = time.time() - t0
        eta = (len(PROMPTS) - i + 1) * (elapsed / max(1, i - 1)) if i > 1 else 0
        print(f"  [{i:02d}/{len(PROMPTS)}] {cat:8s} | {prompt[:60]}"
              f"   (eta {eta/60:.1f}min)")

        skin = generate_skin_sdxl(
            pipe, prompt, seed=SEED,
            num_inference_steps=28, guidance_scale=7.0,
        )
        skin = quantize_skin(skin, n_colors=32)
        skin = enforce_symmetry(skin, strength=0.6)

        fname = f"{i:02d}_{cat}_{slug}.png"
        skin.save(skins_dir / fname)

        preview = render_montage(skin, scale=8, with_outer=True)
        preview.save(previews_dir / fname)
        results.append((i, cat, prompt, preview))

    # Build contact sheet: grid of all previews with prompt captions
    cell_w, cell_h = results[0][3].size
    label_h = 36
    cols = 6
    rows = (len(results) + cols - 1) // cols
    gap = 4
    grid_w = cols * (cell_w + gap) - gap
    grid_h = rows * (cell_h + label_h + gap) - gap

    sheet = Image.new("RGBA", (grid_w, grid_h), (245, 245, 248, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 11)
    except OSError:
        font = ImageFont.load_default()

    for i, (idx, cat, prompt, preview) in enumerate(results):
        r, c = divmod(i, cols)
        x = c * (cell_w + gap)
        y = r * (cell_h + label_h + gap)
        sheet.paste(preview, (x, y))
        # Caption: idx + truncated prompt
        cap_y = y + cell_h + 2
        # Wrap prompt to 2 lines if needed
        words = prompt.split()
        line, lines = "", []
        for w in words:
            if len(line) + len(w) + 1 <= 28:
                line = (line + " " + w).strip()
            else:
                lines.append(line); line = w
        if line: lines.append(line)
        if len(lines) > 2:
            lines = lines[:2]; lines[1] = lines[1][:25] + "…"
        draw.text((x + 4, cap_y), f"{idx:02d} {cat}",
                   fill=(80, 80, 90, 255), font=font)
        draw.multiline_text((x + 4, cap_y + 12), "\n".join(lines),
                             fill=(20, 20, 30, 255), font=font, spacing=1)

    sheet_path = OUT_DIR / "contact_sheet.png"
    sheet.save(sheet_path)
    review_path = make_review_thumb(sheet_path)
    print(f"\ncontact sheet: {sheet_path} ({sheet.size[0]}x{sheet.size[1]})")
    print(f"review thumb : {review_path}")

    # Index file for the UI to discover
    index_lines = ["# Showcase prompts index", ""]
    for idx, cat, prompt, _ in results:
        slug = _slug(prompt)
        fname = f"{idx:02d}_{cat}_{slug}.png"
        index_lines.append(f"{idx:02d}\t{cat}\t{prompt}\t{fname}")
    (OUT_DIR / "index.tsv").write_text("\n".join(index_lines), encoding="utf-8")
    print(f"index file   : {OUT_DIR / 'index.tsv'}")

    total = time.time() - t0
    print(f"\ndone in {total/60:.1f}min ({total/len(PROMPTS):.1f}s/skin)")


if __name__ == "__main__":
    main()
