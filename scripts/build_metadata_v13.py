"""Build balanced training metadata_v13.jsonl from 65K HF dump.

D-1 마무리 단계 (2026-05-08):
1. metadata.jsonl 65K 전체를 다시 categorize (rare ingest 후 데이터 반영)
2. Greedy rare-first 균등 샘플링 (cap-per-category)
3. 긴 narrative caption → 짧은 학습용 caption_short 추출 (rule-based)
4. uncategorized 일부 포함 (variety)

Output: data/metadata_v13.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_caption_categories import categorize_caption  # noqa: E402

# Color and clothing keyword vocabulary for short-caption synthesis.
# Order matters: more specific first (so "navy blue" can match "navy" before "blue").
COLOR_KEYWORDS = [
    # Specific
    "crimson", "scarlet", "navy", "teal", "cyan", "magenta",
    "lime", "maroon", "beige", "ivory", "charcoal",
    # Metal/special
    "golden", "gold", "silver", "bronze", "copper", "platinum",
    # Modifiers
    "neon", "rainbow", "pastel",
    # Primary
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    # Neutral
    "black", "white", "gray", "grey", "brown",
    # Modifiers (use sparingly — they often combine with above)
    "dark", "light", "bright", "pale", "deep",
]

CLOTHING_KEYWORDS = [
    # Body wear
    "kimono", "haori", "yukata",
    "armor", "armour", "plate", "chainmail",
    "robe", "cloak", "cape", "hooded",
    "dress", "gown", "tunic", "kilt",
    "uniform", "suit", "hoodie", "jacket", "coat", "vest", "shirt",
    # Lower body
    "trousers", "jeans", "skirt", "leggings",
    # Headwear
    "helmet", "crown", "headband", "headdress", "tricorn",
    # Eyewear
    "goggles", "sunglasses", "monocle", "eyepatch",
    # Hand-held / weapons
    "katana", "sword", "staff", "wand", "bow", "shield", "axe",
    "spear", "dagger", "scythe", "hammer",
    # Body features
    "wings", "tail", "horns", "ears", "fur",
]


def extract_features(caption: str, max_each: int = 3) -> tuple[list[str], list[str]]:
    """Find color and clothing keywords mentioned in the caption."""
    text_l = caption.lower()
    found_colors: list[str] = []
    found_items: list[str] = []
    for kw in COLOR_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", text_l):
            if kw not in found_colors:
                found_colors.append(kw)
            if len(found_colors) >= max_each:
                break
    for kw in CLOTHING_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", text_l):
            if kw not in found_items:
                found_items.append(kw)
            if len(found_items) >= max_each:
                break
    return found_colors, found_items


def synthesize_short_caption(
    categories: list[str],
    primary: str,
    narrative: str,
    max_cats: int = 2,
    max_colors: int = 2,
    max_items: int = 2,
) -> str:
    """Build a short training caption from categories + extracted color/item keywords.

    Examples:
      cats=[anime, samurai], colors=[red, black], items=[kimono, katana]
        -> "anime samurai with red black kimono and katana"
      cats=[vampire], colors=[dark], items=[dress]
        -> "vampire with dark dress"
      cats=[mecha], no colors/items
        -> "mecha character"
      cats=[uncategorized] (primary='uncategorized')
        -> falls back to first 12 words of narrative
    """
    if primary == "uncategorized":
        # Fallback: just take a chunk of the narrative without prefix
        if not narrative:
            return "minecraft character"
        text = re.sub(r"^[^a-z]*(the |a |an )", "", narrative.strip(), flags=re.IGNORECASE)
        words = text.split()[:12]
        return " ".join(words).rstrip(",.;:")

    colors, items = extract_features(narrative)

    # Build category prefix (primary + one extra rare-ish category)
    cats_used = [primary]
    for c in categories:
        if c != primary and c not in cats_used:
            cats_used.append(c)
            if len(cats_used) >= max_cats:
                break
    cat_str = " ".join(cats_used)

    # Avoid color/item duplicates with categories (e.g., 'armor' is both)
    items = [i for i in items if i not in cats_used][:max_items]
    colors = colors[:max_colors]

    if not colors and not items:
        return f"{cat_str} character"

    parts: list[str] = []
    if colors:
        parts.append(" ".join(colors))
    if items:
        if len(items) == 1:
            parts.append(items[0])
        else:
            parts.append(" and ".join(items[:2]))

    desc = " ".join(parts) if parts else ""
    return f"{cat_str} with {desc}".strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/metadata.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/metadata_v13.jsonl"))
    ap.add_argument("--cap-per-category", type=int, default=2500)
    ap.add_argument("--uncategorized-cap", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    # Pass 1: read + categorize (caption_short synthesized after primary_category is chosen below)
    records: list[dict] = []
    with args.src.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["categories"] = categorize_caption(rec.get("caption_auto") or "")
            records.append(rec)

    print(f"Total records read: {len(records):,}")
    uncategorized = [r for r in records if not r["categories"]]
    categorized = [r for r in records if r["categories"]]
    print(f"  uncategorized: {len(uncategorized):,}")
    print(f"  categorized:   {len(categorized):,}")

    # Compute global category frequencies (after rare ingest)
    cat_freq: Counter[str] = Counter()
    for r in categorized:
        for c in r["categories"]:
            cat_freq[c] += 1

    print(f"\n=== Updated category frequencies (after rare ingest) ===")
    for cat, count in cat_freq.most_common():
        print(f"  {cat:<14} {count:>6,}")

    # Greedy rare-first sampling: process records in order of their rarest category
    random.shuffle(categorized)
    categorized.sort(key=lambda r: min(cat_freq[c] for c in r["categories"]))

    selected: list[dict] = []
    cat_used: Counter[str] = Counter()
    for rec in categorized:
        # Find first non-full category in this record's matches (rarest first)
        rec_cats = sorted(rec["categories"], key=lambda c: cat_freq[c])
        chosen = next((c for c in rec_cats if cat_used[c] < args.cap_per_category), None)
        if chosen is None:
            continue
        # Charge all matched categories that still have room
        for c in rec["categories"]:
            if cat_used[c] < args.cap_per_category:
                cat_used[c] += 1
        rec["primary_category"] = chosen
        selected.append(rec)

    # Add uncategorized variety
    take_uncat = min(args.uncategorized_cap, len(uncategorized))
    random.shuffle(uncategorized)
    for rec in uncategorized[:take_uncat]:
        rec["primary_category"] = "uncategorized"
        selected.append(rec)

    # Now synthesize caption_short for each selected record using its primary_category
    for rec in selected:
        rec["caption_short"] = synthesize_short_caption(
            categories=rec.get("categories") or [],
            primary=rec["primary_category"],
            narrative=rec.get("caption_auto") or "",
        )

    random.shuffle(selected)

    # Stats
    print(f"\nFinal selection: {len(selected):,} records")
    final_counts = Counter(r["primary_category"] for r in selected)
    print(f"\n{'category':<14} {'count':>5}")
    for cat, count in final_counts.most_common():
        bar = "#" * int(count / 50)
        print(f"  {cat:<14} {count:>5}  {bar}")

    # Caption length stats
    cap_lens = [len(r["caption_short"].split()) for r in selected if r["caption_short"]]
    if cap_lens:
        print(f"\nCaption (short) word counts:")
        print(f"  min={min(cap_lens)}, mean={sum(cap_lens)/len(cap_lens):.1f}, max={max(cap_lens)}")

    # Write
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fout:
        for rec in selected:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(selected):,} records to {args.out}")

    # Sample 5 short captions for sanity
    print(f"\n=== Sample captions (5 random) ===")
    for r in random.sample(selected, min(5, len(selected))):
        cats = ",".join(r.get("categories", []) or ["(uncat)"])
        print(f"  [{r['primary_category']:<12}] cats={cats}")
        print(f"    short: {r['caption_short'][:120]}")


if __name__ == "__main__":
    main()
