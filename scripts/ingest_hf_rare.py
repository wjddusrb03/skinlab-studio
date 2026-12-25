"""Ingest only rare-category skins from HF 900K to balance the dataset.

Streams the full HF dataset and only saves skins whose caption matches one
of the rare categories (anime, mecha, pirate, samurai, etc.) — categories
that were severely underrepresented (<200 records) in our existing 50K dump.

Per-category soft cap (default 1500) prevents one keyword from dominating;
once all rare categories hit the cap (or the parquet stream ends), we stop.

Idempotent vs. existing data/metadata.jsonl (sha256 dedup is handled by the
underlying ingest function).

Usage:
    python scripts/ingest_hf_rare.py
    python scripts/ingest_hf_rare.py --target-per-cat 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Reuse the categorization logic from the analysis script.
sys.path.insert(0, str(Path(__file__).parent))
from analyze_caption_categories import CATEGORIES, categorize_caption  # noqa: E402

from src.data.sources.huggingface_ds import ingest_hf_dataset

# Rare categories from analyze_caption_categories.py output (50K analysis,
# under 200 records). These are exactly the concepts pa_v1 generalizes
# poorly on, so boosting them is the priority.
RARE_CATEGORIES: set[str] = {
    "anime", "mecha", "pirate", "samurai", "witch", "vampire", "demon",
    "viking", "astronaut", "kimono", "fairy", "elf", "dragon", "kid",
    "wolf", "bear", "dog", "fox", "cat", "maid", "scifi", "neon",
    "pastel", "archer", "chef", "doctor", "police", "firefighter",
    "dwarf", "orc", "angel",
}


def make_filter(target_per_cat: int):
    """Return a stateful row_filter that keeps a row iff:
    - its caption matches at least one rare category
    - that category hasn't yet hit `target_per_cat`
    Updates internal counters on each accepted row.
    """
    cat_counts: Counter[str] = Counter()

    def row_filter(row: dict) -> bool:
        caption = row.get("text") or ""
        if not isinstance(caption, str):
            return False
        cats = categorize_caption(caption)
        rare_hits = [c for c in cats if c in RARE_CATEGORIES]
        if not rare_hits:
            return False
        # Accept only if at least one of its rare categories still has room.
        useful = [c for c in rare_hits if cat_counts[c] < target_per_cat]
        if not useful:
            return False
        for c in useful:
            cat_counts[c] += 1
        # Print progress every 100 saves.
        total = sum(cat_counts.values())
        if total % 100 == 0:
            print(f"  [progress] saved={total}, "
                  f"remaining_cats={sum(1 for c in RARE_CATEGORIES if cat_counts[c] < target_per_cat)}")
        return True

    def is_done() -> bool:
        return all(cat_counts[c] >= target_per_cat for c in RARE_CATEGORIES)

    row_filter.counts = cat_counts  # type: ignore[attr-defined]
    row_filter.is_done = is_done    # type: ignore[attr-defined]
    return row_filter


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="summykai/minecraft-skins-captioned-900k")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--target-per-cat", type=int, default=1500,
                   help="cap per rare category (default 1500)")
    p.add_argument("--license", default="mit")
    args = p.parse_args()

    print(f"Boosting {len(RARE_CATEGORIES)} rare categories, target {args.target_per_cat} each.")
    print(f"Max possible new records: ~{len(RARE_CATEGORIES) * args.target_per_cat:,}")
    print()

    flt = make_filter(args.target_per_cat)

    stats = ingest_hf_dataset(
        dataset_name=args.dataset,
        output_root=args.root,
        license_label=args.license,
        row_filter=flt,
    )

    print()
    print("=== Per-category counts (newly saved) ===")
    counts = flt.counts  # type: ignore[attr-defined]
    for cat in sorted(RARE_CATEGORIES):
        c = counts.get(cat, 0)
        marker = " HIT_CAP" if c >= args.target_per_cat else ""
        print(f"  {cat:<14} {c:>5}{marker}")

    print()
    print("=== Ingest stats ===")
    print(json.dumps(stats.as_dict(), indent=2))


if __name__ == "__main__":
    main()
