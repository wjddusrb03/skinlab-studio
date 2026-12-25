"""UV-region composite: pa_v2 head + pa_v4 body.

Re-uses skins from the existing pa_v2 and pa_v4 anime eval grids.
For each (prompt, seed) pair, copies the y=0..16 strip (head + hat
region) from pa_v2 onto pa_v4's skin, leaving torso/arms/legs/outer
intact. Builds a 3-row comparison grid:
  row 0: pa_v2 alone (good face, weaker body)
  row 1: pa_v4 alone (better body, weaker face)
  row 2: pa_v4 + v2-head composite (best of both)
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts._review_thumb import make_review_thumb
from src.data.skin_io import load_skin
from src.data.skin_render import render_view

V2_DIR = Path("eval/pa_v2-final-anime-v2/skins")
V4_DIR = Path("eval/pa_v4-anime-v2/skins")
OUT_DIR = Path("eval/_uv_composite_v2head_v4body")

PROMPTS = [
    "anime maid girl with white apron and frilly headband",
    "anime demon girl with red horns and dark gothic dress",
    "anime catboy with brown cat ears and orange hoodie",
    "anime pirate captain with black eyepatch and tricorn hat",
    "anime mecha pilot in white helmet and blue combat suit",
]
SEEDS = [0, 42, 1234]

# y=0..16 covers ALL head-related rects (HEAD top/bottom/sides + HAT top/bottom/sides)
HEAD_STRIP = (0, 0, 64, 16)


def composite_head(v4_skin: Image.Image, v2_skin: Image.Image) -> Image.Image:
    """Replace v4's head strip (y=0..16) with v2's."""
    out = v4_skin.copy()
    head = v2_skin.crop(HEAD_STRIP)
    out.paste(head, (0, 0))
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skins_dir = OUT_DIR / "skins"
    skins_dir.mkdir(exist_ok=True)

    # cells[row][p][s] = preview
    rows_data: dict[str, list[list[Image.Image]]] = {
        "pa_v2 only (good face)": [],
        "pa_v4 only (better body)": [],
        "composite v2-head + v4-body": [],
    }

    # method_data[method_label][prompt_idx][seed_idx] = preview
    method_data: dict[str, list[list[Image.Image]]] = {
        "pa_v2 only": [],
        "pa_v4 only": [],
        "v2 head + v4 body": [],
    }
    for pi, prompt in enumerate(PROMPTS):
        v2_row, v4_row, comp_row = [], [], []
        for seed in SEEDS:
            fname = f"p{pi:02d}_s{seed}.png"
            v2 = load_skin(V2_DIR / fname)
            v4 = load_skin(V4_DIR / fname)
            comp = composite_head(v4, v2)
            comp.save(skins_dir / fname)
            for skin, row in ((v2, v2_row), (v4, v4_row), (comp, comp_row)):
                row.append(render_view(skin, "front", scale=10, with_outer=True,
                                        bg=(255, 255, 255, 255)))
        method_data["pa_v2 only"].append(v2_row)
        method_data["pa_v4 only"].append(v4_row)
        method_data["v2 head + v4 body"].append(comp_row)

    # Layout: rows = prompts (5), col-blocks = methods (3), each col-block has 3 seed thumbnails
    sample = method_data["pa_v2 only"][0][0]
    cell_w, cell_h = sample.size
    label_w = 200
    header_h = 30
    block_w = cell_w * len(SEEDS) + 8  # gap between method blocks
    grid_w = label_w + block_w * 3
    grid_h = header_h + cell_h * len(PROMPTS) + 4 * (len(PROMPTS) - 1)

    canvas = Image.new("RGBA", (grid_w, grid_h), (32, 32, 32, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_lbl = font_hdr

    # Method column headers
    method_colors = [(180, 220, 255, 255), (180, 255, 180, 255),
                     (255, 220, 120, 255)]
    methods = list(method_data.keys())
    for mi, mname in enumerate(methods):
        x = label_w + mi * block_w + 8
        draw.text((x, 6), mname, fill=method_colors[mi], font=font_hdr)

    # Prompt rows
    for pi, prompt in enumerate(PROMPTS):
        y_top = header_h + pi * (cell_h + 4)
        short = prompt.replace("anime ", "").split(" with ")[0].split(" in ")[0]
        draw.text((6, y_top + cell_h // 2 - 8), short[:24],
                  fill=(220, 220, 220, 255), font=font_lbl)
        for mi, mname in enumerate(methods):
            x = label_w + mi * block_w
            for si in range(len(SEEDS)):
                canvas.paste(method_data[mname][pi][si],
                              (x + si * cell_w, y_top))

    grid_path = OUT_DIR / "comparison.png"
    canvas.save(grid_path)
    print(f"wrote {grid_path} ({canvas.size[0]}x{canvas.size[1]})")
    review = make_review_thumb(grid_path)
    print(f"wrote {review} (Claude-safe thumbnail)")


if __name__ == "__main__":
    main()
