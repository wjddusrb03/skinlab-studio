"""Pick N random ingested skins and render a grid montage for visual review."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from src.data.skin_io import load_skin
from src.data.skin_render import render_view


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("data/processed/_sample_grid.png"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    metadata_path = args.root / "data" / "metadata.jsonl"
    raw_root = args.root / "data" / "raw"

    records: list[dict] = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    rng = random.Random(args.seed)
    picked = rng.sample(records, min(args.n, len(records)))

    rendered: list[Image.Image] = []
    captions: list[str] = []
    for r in picked:
        skin_path = raw_root / r["relpath"].replace("\\", "/")
        try:
            skin = load_skin(skin_path)
        except Exception as e:
            print(f"skip {skin_path}: {e}")
            continue
        rendered.append(render_view(skin, view="front", scale=args.scale, with_outer=True))
        cap = r.get("caption_auto") or ""
        captions.append((cap[:60] + "...") if len(cap) > 60 else cap)

    if not rendered:
        print("no skins to render")
        return

    rows = (len(rendered) + args.cols - 1) // args.cols
    cell_w = max(img.width for img in rendered) + 4
    cell_h = max(img.height for img in rendered) + 4

    grid = Image.new("RGBA", (cell_w * args.cols, cell_h * rows), (255, 255, 255, 255))
    for i, img in enumerate(rendered):
        r_i = i // args.cols
        c_i = i % args.cols
        x = c_i * cell_w + (cell_w - img.width) // 2
        y = r_i * cell_h + (cell_h - img.height) // 2
        grid.paste(img, (x, y), img)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.out)

    print(f"wrote sample grid: {args.out}")
    print()
    print("captions (sample):")
    for i, cap in enumerate(captions[:6]):
        print(f"  [{i}] {cap}")


if __name__ == "__main__":
    main()
