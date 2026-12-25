"""Extract head front face (8x8 px) from each skin, upscale to 256x256.

Why: SD 1.5 VAE downsamples 8x. A 64x64 skin becomes an 8x8 latent, with the
head front face squeezed into a single 1x1 latent cell — far too little
representational capacity for a face.

By cropping out just the 8x8 head front and upscaling NEAREST to 256x256, we
get a 32x32 latent at training time. The head face now occupies the FULL
32x32 latent grid — 1024 cells of capacity instead of 1.

We composite hat (head outer layer) over base before cropping so the model
sees what the player actually sees in-game.

Output:
  data/raw/face_v10/<sha>.png       256x256 face crops
  data/metadata_v10_face.jsonl      training records (caption preserved)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.data.skin_format import get_body_parts
from src.data.skin_io import load_skin

FACE_TRIGGER = "mcface_v10"


def extract_face(skin: Image.Image, *, with_hat: bool = True) -> Image.Image:
    """Return an 8x8 RGBA crop of head front, with hat alpha-composited on top."""
    parts = get_body_parts("classic")
    base_uv = parts["head"].faces()["front"]
    base = skin.crop(base_uv).convert("RGBA")
    if with_hat:
        hat_uv = parts["hat"].faces()["front"]
        hat = skin.crop(hat_uv).convert("RGBA")
        # alpha composite hat over base
        out = Image.alpha_composite(base, hat)
    else:
        out = base
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--in-meta", type=Path, default=Path("data/metadata_v3.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("data/raw/face_v10"))
    p.add_argument("--out-meta", type=Path, default=Path("data/metadata_v10_face.jsonl"))
    p.add_argument("--target-size", type=int, default=256,
                   help="upscale 8x8 face to this resolution (NEAREST)")
    p.add_argument("--min-face-opacity", type=float, default=0.6,
                   help="skip faces whose opaque pixel ratio is below this")
    args = p.parse_args()

    in_path = args.root / args.in_meta
    raw_root = args.root / "data" / "raw"
    out_dir = args.root / args.out_dir
    out_meta = args.root / args.out_meta
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
    print(f"input: {len(records):,} skin records")

    out_records: list[dict] = []
    skipped = 0
    for r in tqdm(records, desc="extract face"):
        skin_path = raw_root / r["relpath"].replace("\\", "/")
        try:
            skin = load_skin(skin_path)
        except Exception:
            skipped += 1
            continue

        face = extract_face(skin, with_hat=True)
        # Skip empty/sparse faces
        arr = np.asarray(face)
        opaque_ratio = float((arr[..., 3] >= 128).mean())
        if opaque_ratio < args.min_face_opacity:
            skipped += 1
            continue

        # Upscale NEAREST
        face_up = face.resize((args.target_size, args.target_size), Image.NEAREST)

        # Save
        content_hash = hashlib.sha256(face_up.tobytes()).hexdigest()[:16]
        out_path = out_dir / f"{content_hash}.png"
        face_up.save(out_path, format="PNG", optimize=True)

        # Build caption: trigger + category + short caption
        parts_caption = [FACE_TRIGGER]
        if r.get("category_v3"):
            parts_caption.append(str(r["category_v3"]))
        short = (r.get("caption_short") or "").strip()
        if short:
            parts_caption.append(short)
        caption = ", ".join(parts_caption)

        out_records.append({
            "source": r.get("source"),
            "source_id": r.get("sha256"),
            "license": r.get("license"),
            "scraped_date": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "relpath": str(Path(out_dir.name) / f"{content_hash}.png").replace("/", "\\"),
            "sha256": hashlib.sha256(open(out_path, "rb").read()).hexdigest(),
            "phash": content_hash,
            "model_type": "face",
            "outer_layers": [],
            "tags": [],
            "title": None,
            "author": None,
            "caption_auto": caption,
            "caption_short": caption,  # already prepared
            "category_v3": r.get("category_v3"),
            "unique_colors": r.get("unique_colors"),
            "opaque_ratio": round(opaque_ratio, 4),
            "_face_size": args.target_size,
        })

    out_meta.parent.mkdir(parents=True, exist_ok=True)
    with open(out_meta, "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(out_records):,} face records  (skipped {skipped:,})")
    print(f"  PNGs: {out_dir}")
    print(f"  meta: {out_meta}")


if __name__ == "__main__":
    main()
