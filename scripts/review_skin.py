"""Review and optionally revise a 64x64 skin, saving each decision separately."""

import argparse
import json
import os
from pathlib import Path

from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.retouch import REGIONS, changes, inpaint, validate_skin
from src.inference.review import Reviewer
from src.inference.studio import blender_job, review_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("skin", type=Path)
    ap.add_argument("prompt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=["classic", "slim"], default="classic")
    ap.add_argument("--regions", nargs="+", choices=list(REGIONS), default=[])
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--allow-flat", action="store_true")
    ap.add_argument("--blend", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--count", type=int, choices=[1, 2, 3], default=2)
    ap.add_argument("--strength", type=float, default=0.95)
    ap.add_argument(
        "--lora",
        type=Path,
        default=Path(os.environ.get("SKIN_LORA_DIR", "checkpoints/sdxl_lora_pa_v2/final")),
    )
    args = ap.parse_args()
    if not args.prompt.strip() or not 0.3 <= args.strength <= 1 or not 0 <= args.seed <= 2147483647:
        ap.error("Check prompt, strength and seed")
    if args.regions and not args.lora.is_dir():
        ap.error("Editing needs an SDXL skin LoRA folder")
    if len(args.regions) != len(set(args.regions)) or {"head", "face"}.issubset(args.regions):
        ap.error("Select non-overlapping regions only")
    with Image.open(args.skin) as src:
        if src.size != (64, 64):
            ap.error("64x64 skin required")
        current = src.convert("RGBA")
    validate_skin(current, args.model)
    ref = None
    if args.reference:
        with Image.open(args.reference) as src:
            ref = src.convert("RGBA")
            ref.thumbnail((768, 768), Image.Resampling.LANCZOS)
    args.out.mkdir(parents=True, exist_ok=False)
    current.save(args.out / "original.png")
    reviewer = Reviewer()
    pipe = None
    history = []
    for stage, region in enumerate(args.regions or [None]):
        variants = [current]
        settings = {}
        if region:
            if pipe is None:
                from src.inference.generate_sdxl import load_sdxl_pipeline

                pipe = load_sdxl_pipeline(lora_dir=args.lora, enable_ip_adapter=True)
            settings = dict(
                seed=args.seed,
                count=args.count,
                strength=args.strength,
                ref_scale=0.4 if ref else 0,
            )
            for i in range(args.count):
                variants.append(
                    inpaint(
                        pipe,
                        current,
                        args.prompt,
                        region,
                        args.seed + i,
                        args.strength,
                        ref.convert("RGB") if ref else None,
                        arm=args.model,
                    )
                )
        folder = args.out / f"{stage + 1:02}_{region or 'check'}"
        result, pairs = review_batch(
            reviewer,
            folder,
            variants,
            args.model,
            args.prompt,
            ref,
            region,
            not args.allow_flat,
            not args.no_balance,
            settings,
        )
        choice = result["order"][0]
        new = variants[choice]
        record = dict(
            region=region,
            selected=choice,
            changed=changes(current, new, region, args.model) if region else 0,
            before=result["rows"][0]["score"],
            after=result["rows"][choice]["score"],
        )
        history.append(record)
        current = new
        print(record, flush=True)
        for view, img in zip(("front", "back"), pairs[choice], strict=True):
            img.save(args.out / f"{view}.png")
        current.save(args.out / "skin.png")
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.blend:
        path = args.out / "skin.glb"
        path.write_bytes(export_glb(current, args.model))
        blender_job(path, args.out / "project", blend=True)


if __name__ == "__main__":
    main()
