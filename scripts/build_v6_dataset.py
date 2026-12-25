"""Filter v3 metadata down to "simple" skins for v6 training.

Goal: train on skins that already have a tight, hard pixel palette so the model
learns hard-edged pixel-art rather than gradient-noisy outputs.

Filter from data/metadata_v3.jsonl:
  - unique_colors <= 60 (already recorded in metadata_v3)
  - keep at most 5000 records (preserve category distribution)

Output: data/metadata_v6_simple.jsonl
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
    p.add_argument("--out-meta", type=Path, default=Path("data/metadata_v6_simple.jsonl"))
    p.add_argument("--max-colors", type=int, default=60)
    p.add_argument("--target", type=int, default=5000)
    args = p.parse_args()

    in_path = args.root / args.in_meta
    out_path = args.root / args.out_meta

    records = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
    print(f"input: {len(records):,} records")

    # Filter by unique_colors (recorded by filter_dataset.py during v3 build)
    kept = [r for r in records if r.get("unique_colors", 999) <= args.max_colors]
    print(f"after color filter (≤ {args.max_colors}): {len(kept):,}")

    # Stratified downsample by category
    rng = random.Random(42)
    if len(kept) > args.target:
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
    print(f"final: {len(kept):,}")
    print("category distribution:")
    for k, v in cat_counter.most_common():
        print(f"  {k:20s} {v:>5,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
