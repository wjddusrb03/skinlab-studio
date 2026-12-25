"""Build v7 dataset: skins with rich captions, colorful palette, and full outer.

Goal: train a model that captures more detail (faces, patterns) by selecting
training records that already have those properties.

Filter from data/metadata_v3.jsonl:
  - caption_auto length >= 250 chars (rich VLM-described skins)
  - 30 <= unique_colors <= 120 (avoid both single-color and noise-heavy)
  - opaque_ratio in 0.55..0.85 (well-formed character)
  - has hat outer layer (head detail likely)
  - model_type = classic
  - target ~3000 records (smaller, higher signal)

Output: data/metadata_v7_rich.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--in-meta", type=Path, default=Path("data/metadata_v3.jsonl"))
    p.add_argument("--out-meta", type=Path, default=Path("data/metadata_v7_rich.jsonl"))
    p.add_argument("--min-caption-len", type=int, default=250)
    p.add_argument("--min-colors", type=int, default=30)
    p.add_argument("--max-colors", type=int, default=120)
    p.add_argument("--min-opaque", type=float, default=0.55)
    p.add_argument("--max-opaque", type=float, default=0.85)
    p.add_argument("--target", type=int, default=3000)
    args = p.parse_args()

    in_path = args.root / args.in_meta
    out_path = args.root / args.out_meta

    records = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
    print(f"input: {len(records):,} records")

    rejects = Counter()
    kept: list[dict] = []
    for r in records:
        cap = r.get("caption_auto") or ""
        if len(cap) < args.min_caption_len:
            rejects["short_caption"] += 1
            continue
        uc = r.get("unique_colors")
        if uc is None or not (args.min_colors <= uc <= args.max_colors):
            rejects["color_count"] += 1
            continue
        op = r.get("opaque_ratio")
        if op is None or not (args.min_opaque <= op <= args.max_opaque):
            rejects["opaque_ratio"] += 1
            continue
        outer = r.get("outer_layers") or []
        if "hat" not in outer:
            rejects["no_hat"] += 1
            continue
        if r.get("model_type") != "classic":
            rejects["non_classic"] += 1
            continue
        kept.append(r)

    print(f"after filters: {len(kept):,}")
    for k, v in rejects.most_common():
        print(f"  reject {k}: {v:,}")

    if len(kept) > args.target:
        rng = random.Random(42)
        by_cat: dict[str, list[dict]] = {}
        for r in kept:
            by_cat.setdefault(r.get("category_v3") or "_uncat", []).append(r)
        keep_per_cat = {
            c: max(1, int(round(args.target * len(rs) / len(kept))))
            for c, rs in by_cat.items()
        }
        sampled: list[dict] = []
        for c, rs in by_cat.items():
            rng.shuffle(rs)
            sampled.extend(rs[: keep_per_cat[c]])
        rng.shuffle(sampled)
        kept = sampled[: args.target]

    cat_counter = Counter(r.get("category_v3") or "_uncat" for r in kept)
    print(f"\nfinal: {len(kept):,}")
    print("category distribution:")
    for k, v in cat_counter.most_common():
        print(f"  {k:20s} {v:>5,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
