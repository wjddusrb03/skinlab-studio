"""Generate synthetic skins for rare categories using pa_v2 model.

Phase D-3 step B (2026-05-10): self-distillation to boost categories that HF
data couldn't supply (cat, fox, vampire, viking, maid, demon, angel — all
under 100 records in metadata_v14).

For each (prompt, seed) pair:
1. Generate with pa_v2 SDXL pipeline
2. Quantize to N colors (default 32)
3. Validate skin format
4. SHA dedup against existing metadata.jsonl
5. Save PNG to data/raw/synth_pa_v2_rare/<sha>.png
6. Append SkinRecord to data/metadata.jsonl

Output:
- data/raw/synth_pa_v2_rare/<sha[:2]>/<sha>.png
- New rows in data/metadata.jsonl with source='synth_pa_v2_rare',
  primary_category set, caption_short = the prompt itself
"""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import torch
from tqdm import tqdm

from src.data.dedup import quantized_phash
from src.data.metadata import MetadataStore, SkinRecord, sha256_bytes, utc_now
from src.data.skin_io import has_outer_layer
from src.data.validate import validate_skin
from src.inference.generate_sdxl import generate_skin_sdxl, load_sdxl_pipeline
from src.inference.quantize import quantize_skin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path,
                    default=Path("data/synthetic_prompts_rare.jsonl"))
    ap.add_argument("--lora", type=Path,
                    default=Path("checkpoints/sdxl_lora_pa_v2/final"))
    ap.add_argument("--out-root", type=Path, default=Path.cwd())
    ap.add_argument("--seeds-per-prompt", type=int, default=10)
    ap.add_argument("--steps", type=int, default=28,
                    help="diffusion steps (SDXL default 28)")
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--resolution", type=int, default=768)
    ap.add_argument("--quantize", type=int, default=32)
    ap.add_argument("--source-tag", default="synth_pa_v2_rare")
    args = ap.parse_args()

    # Load prompts
    prompts: list[dict] = []
    with args.prompts.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(json.loads(line))
    n_total = len(prompts) * args.seeds_per_prompt
    print(f"Loaded {len(prompts)} prompts × {args.seeds_per_prompt} seeds = {n_total} skins")

    # Load pipeline (one-time)
    print(f"Loading SDXL pipeline (lora={args.lora})...")
    pipe = load_sdxl_pipeline(
        base_model="stabilityai/stable-diffusion-xl-base-1.0",
        pixel_art_lora="nerijs/pixel-art-xl",
        lora_dir=args.lora,
        dtype=torch.bfloat16,
    )

    # Output dirs
    raw_dir = args.out_root / "data" / "raw" / args.source_tag
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.out_root / "data" / "metadata.jsonl"
    store = MetadataStore(metadata_path)

    saved = 0
    skipped_dup_sha = 0
    skipped_dup_phash = 0
    skipped_invalid = 0
    errors = 0

    pbar = tqdm(total=n_total, desc="generating", unit="skin")
    for prompt_data in prompts:
        category = prompt_data["category"]
        prompt = prompt_data["prompt"]
        for seed in range(args.seeds_per_prompt):
            try:
                skin = generate_skin_sdxl(
                    pipe, prompt,
                    seed=seed,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    resolution=args.resolution,
                )
                if args.quantize > 0:
                    skin = quantize_skin(skin, n_colors=args.quantize)
            except Exception as e:
                errors += 1
                pbar.write(f"[ERR] {category}/{seed}: {e}")
                pbar.update(1)
                continue

            # PNG bytes for sha256
            buf = BytesIO()
            skin.save(buf, format="PNG", optimize=True)
            png = buf.getvalue()
            sha = sha256_bytes(png)

            if store.has_sha(sha):
                skipped_dup_sha += 1
                pbar.update(1)
                continue

            try:
                phash = quantized_phash(skin)
            except Exception:
                skipped_invalid += 1
                pbar.update(1)
                continue

            if store.has_phash(phash):
                skipped_dup_phash += 1
                pbar.update(1)
                continue

            result = validate_skin(skin)
            if not result.ok:
                skipped_invalid += 1
                pbar.update(1)
                continue

            shard = raw_dir / sha[:2]
            shard.mkdir(exist_ok=True)
            out_path = shard / f"{sha}.png"
            out_path.write_bytes(png)

            outer = [k for k, v in has_outer_layer(skin).items() if v]
            record = SkinRecord(
                sha256=sha,
                phash=phash,
                source=args.source_tag,
                source_id=f"{category}_p{prompts.index(prompt_data):03d}_s{seed:02d}",
                source_url=None,
                scraped_date=utc_now(),
                license="self_generated",
                model_type=result.model_type,
                outer_layers=outer,
                caption_auto=prompt,
                relpath=str(out_path.relative_to(args.out_root / "data" / "raw")),
            )
            # Append base record then patch the JSONL line in place to add
            # category info (MetadataStore.append doesn't know our extra fields)
            store.append(record)
            saved += 1
            pbar.update(1)

            if saved % 50 == 0:
                pbar.write(
                    f"  [progress] saved={saved} dup_sha={skipped_dup_sha} "
                    f"dup_phash={skipped_dup_phash} invalid={skipped_invalid} err={errors}"
                )

    pbar.close()

    # Pass 2: patch the appended rows with categories/caption_short/primary_category
    # so build_metadata_v15 can use them directly. We re-read the last `saved` lines.
    print("\nPatching metadata with category info...")
    if saved > 0:
        # Read all lines, patch the synth_pa_v2_rare ones, write back
        all_lines: list[str] = []
        with metadata_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("source") == args.source_tag and "primary_category" not in rec:
                    # Find category from caption (it equals the original prompt)
                    cap = rec.get("caption_auto", "")
                    matched_cat = None
                    for pd in prompts:
                        if pd["prompt"] == cap:
                            matched_cat = pd["category"]
                            break
                    if matched_cat:
                        rec["primary_category"] = matched_cat
                        rec["categories"] = [matched_cat]
                        rec["caption_short"] = cap  # same as prompt
                all_lines.append(json.dumps(rec, ensure_ascii=False))
        with metadata_path.open("w", encoding="utf-8") as f:
            for line in all_lines:
                f.write(line + "\n")

    print()
    print("=== Final stats ===")
    print(f"  saved:               {saved:,}")
    print(f"  skipped_dup_sha:     {skipped_dup_sha:,}")
    print(f"  skipped_dup_phash:   {skipped_dup_phash:,}")
    print(f"  skipped_invalid:     {skipped_invalid:,}")
    print(f"  errors:              {errors:,}")


if __name__ == "__main__":
    main()
