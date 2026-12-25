"""Combine v3 (15K real) + v9_bootstrap (10K synthetic) -> metadata_v12.jsonl.

Both jsonl files use the same record schema (relpath relative to data/raw/),
so the combination is just a concat with a shuffle pass for class balance.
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
    p.add_argument("--v3", type=Path, default=Path("data/metadata_v3.jsonl"))
    p.add_argument("--synth", type=Path, default=Path("data/synth_v9_bootstrap.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/metadata_v12.jsonl"))
    args = p.parse_args()

    v3_path = args.root / args.v3
    synth_path = args.root / args.synth
    out_path = args.root / args.out

    v3 = [json.loads(l) for l in open(v3_path, encoding="utf-8") if l.strip()]
    synth = [json.loads(l) for l in open(synth_path, encoding="utf-8") if l.strip()]
    print(f"v3 (real):       {len(v3):,}")
    print(f"v9_bootstrap:    {len(synth):,}")

    combined = v3 + synth
    rng = random.Random(42)
    rng.shuffle(combined)

    cat = Counter(r.get("category_v3") or "_uncat" for r in combined)
    print(f"\ncombined: {len(combined):,}")
    print("category distribution:")
    for k, v in cat.most_common(15):
        print(f"  {k:20s} {v:>5,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
