"""CLI: render a skin PNG into a montage preview (front/back/left/right)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.skin_io import detect_model_type, load_skin
from src.data.skin_render import render_montage, render_view


def main() -> None:
    p = argparse.ArgumentParser(description="Render a Minecraft skin preview")
    p.add_argument("skin", type=Path, help="Path to a 64x64 (or legacy 64x32) skin PNG")
    p.add_argument("-o", "--out", type=Path, default=None, help="Output PNG path")
    p.add_argument("--scale", type=int, default=8, help="Pixel scale factor (default 8)")
    p.add_argument(
        "--mode",
        choices=["front", "back", "left", "right", "montage"],
        default="montage",
    )
    p.add_argument("--no-outer", action="store_true", help="Skip outer layer overlays")
    p.add_argument("--model", choices=["auto", "classic", "slim"], default="auto")
    args = p.parse_args()

    skin = load_skin(args.skin)
    model = detect_model_type(skin) if args.model == "auto" else args.model

    if args.mode == "montage":
        out = render_montage(skin, model=model, scale=args.scale, with_outer=not args.no_outer)
    else:
        out = render_view(
            skin, view=args.mode, model=model, scale=args.scale, with_outer=not args.no_outer
        )

    out_path = args.out or args.skin.with_name(args.skin.stem + f"_preview_{args.mode}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    print(f"detected model: {model}")
    print(f"wrote preview: {out_path}")


if __name__ == "__main__":
    main()
