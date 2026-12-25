"""Analyze category distribution in HF 50K skin captions.

Counts keyword hits per category in caption_auto/caption_short of all
metadata records, prints the distribution, and writes JSONL with
per-record category labels for downstream balanced sampling.

Output:
    data/metadata_50k_categorized.jsonl  (each record + 'categories' list)
    Console table of category counts and rarity.

Usage:
    python scripts/analyze_caption_categories.py \
        --src data/metadata.jsonl \
        --out data/metadata_50k_categorized.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

# Categories with their trigger keywords. Order matters only for reporting.
CATEGORIES: dict[str, list[str]] = {
    # General archetypes
    "anime":      ["anime", "manga", "kawaii", "chibi", "waifu"],
    "knight":     ["knight", "paladin", "warrior", "soldier", "templar", "crusader"],
    "samurai":    ["samurai", "shogun", "ronin", "katana"],
    "wizard":     ["wizard", "mage", "sorcerer", "magician", "warlock"],
    "witch":      ["witch", "hex", "coven"],
    "ninja":      ["ninja", "shinobi", "assassin"],
    "pirate":     ["pirate", "sailor", "captain", "buccaneer", "corsair"],
    "viking":     ["viking", "berserker", "barbarian", "nordic"],
    "archer":     ["archer", "ranger", "hunter", "bowman"],

    # Sci-fi / future
    "mecha":      ["mecha", "mech ", "robot", "cyborg", "android", "exosuit"],
    "astronaut":  ["astronaut", "spaceman", "cosmonaut", "space suit"],
    "cyberpunk":  ["cyberpunk", "cyber", "hacker", "neon", "futuristic"],
    "scifi":      ["sci-fi", "alien", "ufo", "starship", "galactic"],

    # Dark / mythical
    "vampire":    ["vampire", "dracula", "bloodsucker"],
    "demon":      ["demon", "devil", "diablo", "imp"],
    "angel":      ["angel", "seraph", "holy", "divine"],
    "zombie":     ["zombie", "undead", "ghoul"],
    "skeleton":   ["skeleton", "skull", "bone"],
    "ghost":      ["ghost", "phantom", "spirit", "specter"],
    "dragon":     ["dragon", "drake", "wyvern"],

    # Animals / creature
    "cat":        ["cat girl", "catboy", "neko", "cat ears"],
    "fox":        ["fox spirit", "fox girl", "kitsune", "fox ears"],
    "wolf":       ["wolf", "lycan", "werewolf"],
    "dog":        ["dog", "puppy", "shiba"],
    "bear":       ["bear", "panda"],

    # Civilian / casual
    "school":     ["school", "student", "uniform", "schoolgirl", "schoolboy"],
    "maid":       ["maid", "servant", "butler"],
    "casual":     ["casual", "t-shirt", "jeans", "hoodie", "everyday"],
    "kid":        ["kid", "child", "young boy", "young girl", "boy with", "girl with"],

    # Roles / profession
    "chef":       ["chef", "cook", "baker"],
    "doctor":     ["doctor", "nurse", "medic"],
    "police":     ["police", "cop", "officer"],
    "firefighter":["firefighter", "fireman"],

    # Fantasy / RPG
    "elf":        ["elf", "elven"],
    "dwarf":      ["dwarf", "dwarven"],
    "orc":        ["orc"],
    "fairy":      ["fairy", "pixie", "sprite"],

    # Style markers
    "armor":      ["armor", "plate", "mail", "shield"],
    "robe":       ["robe", "cloak", "cape"],
    "kimono":     ["kimono", "yukata", "haori"],
    "dress":      ["dress", "gown"],
    "hood":       ["hood", "hooded"],

    # Color (also good for diversity check)
    "rainbow":    ["rainbow", "multicolor", "colorful"],
    "neon":       ["neon"],
    "pastel":     ["pastel"],
    "gold":       ["gold", "golden"],
    "silver":     ["silver"],
}


def categorize_caption(text: str) -> list[str]:
    text_l = text.lower()
    hits: list[str] = []
    for cat, keywords in CATEGORIES.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", text_l):
                hits.append(cat)
                break
    return hits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("data/metadata.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/metadata_50k_categorized.jsonl"))
    args = p.parse_args()

    cat_counts: Counter[str] = Counter()
    no_category_count = 0
    multi_category_count = 0
    total = 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.src.open("r", encoding="utf-8") as fin, args.out.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1
            caption = rec.get("caption_auto") or rec.get("caption_short") or ""
            cats = categorize_caption(caption)
            rec["categories"] = cats
            if not cats:
                no_category_count += 1
            elif len(cats) > 1:
                multi_category_count += 1
            for c in cats:
                cat_counts[c] += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Total records: {total:,}")
    print(f"  with at least one category: {total - no_category_count:,}"
          f" ({100 * (total - no_category_count) / max(total, 1):.1f}%)")
    print(f"  with no matching keyword:   {no_category_count:,}"
          f" ({100 * no_category_count / max(total, 1):.1f}%)")
    print(f"  with multiple categories:   {multi_category_count:,}")
    print()
    print(f"{'category':<14} {'count':>7}  {'pct':>6}  bar")
    print("-" * 60)
    for cat, count in cat_counts.most_common():
        pct = 100 * count / max(total, 1)
        bar = "#" * int(pct / 2)
        print(f"{cat:<14} {count:>7,}  {pct:>5.2f}%  {bar}")

    print()
    rare = [c for c, k in cat_counts.items() if k < 200]
    if rare:
        print(f"Rare categories (<200 records): {sorted(rare)}")
    missing = [c for c in CATEGORIES if c not in cat_counts]
    if missing:
        print(f"Missing categories (0 records): {sorted(missing)}")

    print(f"\nWrote categorized metadata to {args.out}")


if __name__ == "__main__":
    main()
