"""Side-by-side comparison of v1 vs v2 inference results."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROMPT_LABELS = [
    "samurai",
    "astronaut",
    "pirate",
    "robot",
    "viking",
    "witch",
    "zombie",
    "rainbow",
]


def main() -> None:
    root = Path("checkpoints")
    v1_dir = root / "sd15_lora_v1" / "test_inference_individual"
    v2_dir = root / "sd15_lora_v2" / "test_inference_individual"

    label_w = 100
    cell = 280
    gap = 10
    header_h = 40
    row_h = cell + 30  # cell + caption space

    canvas_w = label_w + cell * 2 + gap * 3
    canvas_h = header_h + row_h * len(PROMPT_LABELS) + gap

    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font_h = ImageFont.truetype("arial.ttf", 22)
        font_l = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font_h = ImageFont.load_default()
        font_l = ImageFont.load_default()

    # Headers
    draw.text((label_w + gap + cell // 2 - 30, 8), "v1 (5K data, 5K steps)", fill=(20, 20, 20), font=font_h)
    draw.text((label_w + gap * 2 + cell + cell // 2 - 50, 8), "v2 (50K data, 15K steps)", fill=(20, 20, 20), font=font_h)

    for i, label in enumerate(PROMPT_LABELS):
        y = header_h + i * row_h

        # Label column
        draw.text((10, y + cell // 2 - 10), label, fill=(20, 20, 20), font=font_l)

        # v1 preview
        v1_path = v1_dir / f"{label}_preview.png"
        v2_path = v2_dir / f"{label}_preview.png"

        for col, path in enumerate([v1_path, v2_path]):
            if not path.exists():
                draw.text((label_w + gap + col * (cell + gap) + 10, y + 10),
                          f"missing: {path.name}", fill=(200, 0, 0), font=font_l)
                continue
            img = Image.open(path)
            # Resize preview to fit cell, preserving aspect
            scale = min(cell / img.width, cell / img.height)
            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            thumb = img.resize((new_w, new_h), Image.NEAREST)
            x = label_w + gap + col * (cell + gap) + (cell - new_w) // 2
            y_pos = y + (cell - new_h) // 2
            bg = Image.new("RGB", (new_w, new_h), (220, 220, 220))
            if thumb.mode == "RGBA":
                bg.paste(thumb, (0, 0), thumb)
            else:
                bg.paste(thumb, (0, 0))
            canvas.paste(bg, (x, y_pos))

    out = root / "comparison_v1_vs_v2.png"
    canvas.save(out)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
