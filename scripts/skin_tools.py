"""Offline inspection, constrained edits and post-processing for agents and people."""

import argparse
import json
from pathlib import Path

from PIL import Image

from src.data.skin_format import get_body_parts
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference.finish import audit, finish_skin
from src.inference.region_edit import apply_edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", choices=["classic", "slim"], default="classic")
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--glb", type=Path, help="Export a static Blender-compatible GLB")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--edits", type=Path)
    mode.add_argument("--repair", action="store_true")
    parser.add_argument("--allow", nargs="+", choices=list(get_body_parts()), default=[])
    parser.add_argument("--colors", type=int, default=32)
    parser.add_argument("--symmetry", type=float, default=0)
    args = parser.parse_args()
    if bool(args.output) != bool(args.repair or args.edits):
        parser.error("Use --output with --repair or --edits")
    targets = [p.resolve() for p in (args.preview, args.output, args.glb) if p]
    if len(set(targets)) != len(targets) or any(p.exists() for p in targets):
        parser.error("Output and preview must be distinct new files")
    with Image.open(args.input) as source:
        image = source.convert("RGBA")
    report = {"before": audit(image, args.model)}
    if args.layout:
        report["layout"] = {k: v.faces() for k, v in get_body_parts(args.model).items()}
    if args.edits:
        commands = json.loads(args.edits.read_text(encoding="utf-8-sig"))
        image = apply_edits(image, commands, args.allow, args.model)
    elif args.repair:
        image = finish_skin(image, model=args.model, colors=args.colors, symmetry=args.symmetry)
    if args.output:
        report["after"] = audit(image, args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            image.save(f, "PNG")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        with args.preview.open("xb") as f:
            render_montage(image, model=args.model, scale=8).save(f, "PNG")
    if args.glb:
        args.glb.parent.mkdir(parents=True, exist_ok=True)
        with args.glb.open("xb") as f:
            f.write(export_glb(image, args.model))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
