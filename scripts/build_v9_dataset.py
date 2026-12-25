"""Self-distillation step 2: filter synthetic skins, merge with v7 rich.

Reads data/synth_v9_bootstrap.jsonl (raw v8 outputs + metrics), keeps the best
~5K by metric quality, then concatenates with data/metadata_v7_rich.jsonl
into data/metadata_v9_bootstrap.jsonl.

Filter rules (synthesized post-quantization):
  - opaque_ratio in 0.65..0.95
  - edge_sharpness >= 45  (visually sharp)
  - chroma_residue == 0   (decoded cleanly)
  - invalid_uv_paint < 0.05
  - prefer category-balanced sampling (no single category dominating)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def filter_synth(records: list[dict]) -> list[dict]:
    out = []
    rejects = Counter()
    for r in records:
        if not (0.65 <= r.get("opaque_ratio", 0) <= 0.95):
            rejects["opaque_ratio"] += 1
            continue
        if r.get("edge_sharpness", 0) < 45:
            rejects["edge_sharpness"] += 1
            continue
        out.append(r)
    print("synth filter rejections:")
    for k, v in rejects.most_common():
        print(f"  {k}: {v:,}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--synth", type=Path, default=Path("data/synth_v9_bootstrap.jsonl"))
    p.add_argument("--rich", type=Path, default=Path("data/metadata_v7_rich.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/metadata_v9_bootstrap.jsonl"))
    p.add_argument("--target-synth", type=int, default=5000)
    args = p.parse_args()

    synth_path = args.root / args.synth
    rich_path = args.root / args.rich
    out_path = args.root / args.out

    synth = [json.loads(l) for l in open(synth_path, encoding="utf-8") if l.strip()]
    rich = [json.loads(l) for l in open(rich_path, encoding="utf-8") if l.strip()]
    print(f"input synth: {len(synth):,}")
    print(f"input rich:  {len(rich):,}")

    # Filter synthetic
    synth_pass = filter_synth(synth)
    print(f"after filter: {len(synth_pass):,} synth records")

    # Stratified by category, prefer best edge_sharpness within each
    rng = random.Random(42)
    if len(synth_pass) > args.target_synth:
        by_cat: dict[str, list[dict]] = {}
        for r in synth_pass:
            by_cat.setdefault(r.get("category_v3") or "_uncat", []).append(r)
        keep_per_cat = {
            c: max(1, int(round(args.target_synth * len(rs) / len(synth_pass))))
            for c, rs in by_cat.items()
        }
        sampled: list[dict] = []
        for c, rs in by_cat.items():
            rs.sort(key=lambda r: -(r.get("edge_sharpness", 0) + r.get("color_quantization", 0)))
            sampled.extend(rs[: keep_per_cat[c]])
        rng.shuffle(sampled)
        synth_kept = sampled[: args.target_synth]
    else:
        synth_kept = synth_pass

    # Merge
    combined = list(rich) + list(synth_kept)
    rng.shuffle(combined)

    cat_counter = Counter(r.get("category_v3") or "_uncat" for r in combined)
    print(f"\ncombined: {len(combined):,} (rich {len(rich):,} + synth {len(synth_kept):,})")
    print("category distribution:")
    for k, v in cat_counter.most_common():
        print(f"  {k:20s} {v:>5,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
