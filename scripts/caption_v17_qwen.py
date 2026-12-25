"""Re-caption metadata_v16 skins with Qwen2.5-VL using structured prompts.

The 900K-source captions are verbose meta-commentary ("blocky aesthetic typical
of Minecraft...") with no spatial info. The pa_v2 model learned "skin-shaped
noise" because no caption ever said "red shirt on torso, blue pants on legs".

This script re-captions each skin with a STRICT structural prompt that forces
the VLM to describe per-region color/clothing/hair. Output captions are short
(under ~30 words), spatial, and SDXL-CLIP-friendly.

Usage:
  # Smoke test on 10 samples first
  uv run python scripts/caption_v17_qwen.py --limit 10 --out data/_caption_smoke.jsonl

  # Full overnight run on 18K
  uv run python scripts/caption_v17_qwen.py --batch 4 --out data/metadata_v17.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from src.data.skin_io import load_skin
from src.data.skin_render import render_view

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

PROMPT = """LOOK CAREFULLY at this Minecraft player skin. Front view on the LEFT, back view on the RIGHT.

Describe what you ACTUALLY SEE in this exact one-line format:

THEME: head COLOR+ITEM, torso COLOR+ITEM, arms COLOR+ITEM, legs COLOR+ITEM

Where THEME is a 1-3 word noun phrase for the character type that fits THIS specific skin. Use diverse vocabulary — pick whichever fits:
knight, wizard, witch, ninja, samurai, pirate, captain, sailor, soldier, archer, robot, cyborg, alien, demon, devil, angel, ghost, skeleton, zombie, vampire, fairy, princess, prince, mage, monk, priest, hunter, ranger, chef, doctor, farmer, miner, builder, schoolgirl, schoolboy, anime girl, anime boy, casual girl, casual boy, hero, villain, panda, fox, cat, bear, animal, dragon, slime, blob.

For each body region, name the DOMINANT COLOR(S) you actually observe and the visible clothing/hair/armor item. Be SPECIFIC about color (cyan, magenta, lime, navy, beige, crimson — not just "blue" if it's a specific shade). If a region shows skin tone with no clothing, write "bare arms" or "bare legs".

If this is an animal/creature with no clothing, write things like "brown fur" or "white feathers" in each region.

Forbidden words: blocky, pixelated, Minecraft, stylized, video game, character, simple, design.
Do NOT add commentary or guesses about gender or game role.
Total under 30 words. Output ONLY one line."""


def render_input(skin: Image.Image, scale: int = 10) -> Image.Image:
    """Front + back side-by-side, scale=10 -> ~328x320. Best speed/quality
    tradeoff for 7B per VRAM sweep (0.80 s/s at batch=4)."""
    front = render_view(skin, "front", scale=scale, with_outer=True,
                         bg=(255, 255, 255, 255))
    back = render_view(skin, "back", scale=scale, with_outer=True,
                        bg=(255, 255, 255, 255))
    w = front.width + 8 + back.width
    h = max(front.height, back.height)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    out.paste(front.convert("RGB"), (0, 0))
    out.paste(back.convert("RGB"), (front.width + 8, 0))
    return out


def load_model(model_id: str, dtype: torch.dtype = torch.bfloat16):
    print(f"loading {model_id} ({dtype})...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype, device_map="cuda"
    )
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s")
    return processor, model


def caption_batch(processor, model, images: list[Image.Image],
                  max_new_tokens: int = 80) -> list[str]:
    messages_batch = [
        [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": PROMPT},
        ]}]
        for img in images
    ]
    texts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_batch
    ]
    inputs = processor(
        text=texts, images=images,
        return_tensors="pt", padding=True,
    ).to("cuda")
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=1.0, top_p=1.0,
            repetition_penalty=1.3,
        )
    trimmed = [oid[len(iid):] for iid, oid in zip(inputs.input_ids, out_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path,
                    default=Path("data/metadata_v16.jsonl"))
    ap.add_argument("--out", type=Path,
                    default=Path("data/metadata_v17.jsonl"))
    ap.add_argument("--data-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--model", default=DEFAULT_MODEL_ID,
                    help="HF model id (default Qwen2.5-VL-7B). "
                         "Use Qwen/Qwen2.5-VL-3B-Instruct for faster/smaller.")
    ap.add_argument("--resume", action="store_true",
                    help="Skip records already present in --out (by sha256)")
    args = ap.parse_args()

    records = []
    with open(args.inp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
            if args.limit and len(records) >= args.limit:
                break

    already = set()
    if args.resume and args.out.exists():
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    already.add(json.loads(line)["sha256"])
                except Exception:
                    pass
        print(f"resume: {len(already):,} already captioned")

    todo = [r for r in records if r["sha256"] not in already]
    print(f"to caption: {len(todo):,} / {len(records):,}")
    if not todo:
        print("nothing to do")
        return

    processor, model = load_model(args.model)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    f_out = open(args.out, mode, encoding="utf-8")

    t0 = time.time()
    done = 0
    try:
        for i in range(0, len(todo), args.batch):
            batch_recs = todo[i:i + args.batch]
            imgs = []
            valid_recs = []
            for rec in batch_recs:
                full = args.data_root / rec["relpath"].replace("\\", "/")
                try:
                    skin = load_skin(full)
                    imgs.append(render_input(skin))
                    valid_recs.append(rec)
                except Exception as e:
                    print(f"  skip {rec['sha256'][:8]}: {e}")
            if not imgs:
                continue

            captions = caption_batch(processor, model, imgs)

            for rec, cap in zip(valid_recs, captions):
                cap_clean = cap.strip()
                # Preserve old captions for traceability, overwrite the fields
                # train_sdxl reads (caption_short / caption_auto) with the new
                # structured caption so no training-side code change is needed.
                rec["caption_short_v15"] = rec.get("caption_short", "")
                rec["caption_auto_v15"] = rec.get("caption_auto", "")
                rec["caption_structured"] = cap_clean
                rec["caption_short"] = cap_clean
                rec["caption_auto"] = cap_clean
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()

            done += len(valid_recs)
            if done % 50 == 0 or done >= len(todo):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed else 0
                eta = (len(todo) - done) / rate if rate else 0
                print(f"  [{done:,}/{len(todo):,}] {rate:.2f} samples/s, "
                      f"eta {eta/60:.1f} min")
    finally:
        f_out.close()

    print(f"\ndone in {(time.time()-t0)/60:.1f} min, wrote {args.out}")


if __name__ == "__main__":
    main()
