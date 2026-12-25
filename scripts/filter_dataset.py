"""Filter the 50K metadata to a high-quality v3 subset.

Adds two fields to each kept record:
  - `category_v3`: short category token (knight/wizard/...) or None
  - `caption_short`: ≤ 110-char descriptive caption derived from caption_auto

Filters out records that are unlikely to teach the model good pixel-art:
  - non-classic model
  - empty/short auto-caption
  - color count outside 8..120 (single-color or noisy/gradient)
  - opaque_ratio outside 0.55..0.97 (mostly empty / over-stuffed)
  - no outer layer (we want skins that exercise the second layer)

Output: data/metadata_v3.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.data.skin_format import UNUSED_REGIONS
from src.data.skin_io import load_skin


CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "knight": ("knight", "armor", "armour", "paladin", "crusader", "templar"),
    "wizard": ("wizard", "mage", "sorcerer", "sorceress", "robe", "spellcaster", "warlock"),
    "witch": ("witch", "hag"),
    "ninja": ("ninja", "shinobi", "kunoichi"),
    "samurai": ("samurai", "shogun", "ronin", "katana"),
    "pirate": ("pirate", "buccaneer", "corsair", "captain"),
    "astronaut": ("astronaut", "spaceman", "cosmonaut", "space suit", "spacesuit"),
    "archer": ("archer", "ranger", "huntress", "hunter", "bowman"),
    "viking": ("viking", "berserker", "norse", "barbarian"),
    "soldier": ("soldier", "military", "army", "marine", "trooper"),
    "robot": ("robot", "android", "cyborg", "mech"),
    "cyberpunk": ("cyberpunk", "neon", "futuristic", "cyber"),
    "demon": ("demon", "devil", "fiend", "imp"),
    "angel": ("angel", "seraph", "cherub"),
    "zombie": ("zombie", "undead"),
    "skeleton": ("skeleton", "skull", "bone"),
    "vampire": ("vampire", "dracula"),
    "royal": ("king", "queen", "prince", "princess", "royal", "crown"),
    "chef": ("chef", "cook", "baker"),
    "wizard_pop": ("harry potter", "hogwarts"),
    "anime": ("anime", "manga", "kawaii"),
    "animal": ("cat", "fox", "wolf", "rabbit", "panda", "bear", "tiger", "dog ears", "fursona"),
    "alien": ("alien", "extraterrestrial", "martian"),
    "mage_dark": ("necromancer", "lich"),
    "monster": ("monster", "creature", "beast"),
    "warrior": ("warrior", "fighter", "gladiator"),
    "casual": ("casual outfit", "casual clothes", "casual character", "ordinary outfit"),
}

# Order matters: more specific first so "harry potter" beats "wizard"
CATEGORY_ORDER = (
    "wizard_pop", "samurai", "viking", "pirate", "astronaut", "ninja",
    "knight", "archer", "soldier", "cyberpunk", "robot", "demon", "angel",
    "zombie", "skeleton", "vampire", "royal", "chef", "witch", "wizard",
    "alien", "mage_dark", "monster", "warrior", "anime", "animal", "casual",
)


def _build_unused_mask(size: int = 64) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    for x0, y0, x1, y1 in UNUSED_REGIONS:
        mask[y0:y1, x0:x1] = True
    return mask


_UNUSED = _build_unused_mask()


_KEYWORD_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _kw_pattern(kw: str) -> re.Pattern[str]:
    if kw not in _KEYWORD_RE_CACHE:
        # \b doesn't handle multi-word phrases nicely with internal spaces, but our
        # phrases use spaces between word-chars so \b on the outer ends is correct.
        _KEYWORD_RE_CACHE[kw] = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
    return _KEYWORD_RE_CACHE[kw]


def detect_category(caption: str) -> str | None:
    if not caption:
        return None
    for cat in CATEGORY_ORDER:
        for kw in CATEGORY_KEYWORDS[cat]:
            if _kw_pattern(kw).search(caption):
                if cat == "wizard_pop":
                    return "wizard"
                if cat == "mage_dark":
                    return "wizard"
                return cat
    return None


_FIRST_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Words that signal "this sentence is just describing the medium, not the character".
_GENERIC_SIGNALS = (
    "blocky", "pixelated", "voxel", "video game character", "minecraft",
    "reminiscent of", "characteristic of", "iconic", "stylized representation",
    "block-based", "sandbox game", "adventure game", "simple yet distinctive",
    "popular video game", "8-bit", "8 bit", "digital environment",
    "this character is designed", "the figure is rendered",
)

# Words that signal "this sentence has actual content about the skin".
_CONTENT_SIGNALS = (
    "wearing", "wears", "has ", "holding", "holds", "carries", "carrying",
    "dressed in", "attired", "outfit", "armor", "armour", "robe", "cloak",
    "hat", "helmet", "hood", "mask", "hair", "skin tone", "eyes",
    "shirt", "jacket", "vest", "pants", "trousers", "boots", "shoes",
    "color", "colored", "coloured",
    " red ", " blue ", " green ", " yellow ", " purple ", " pink ", " orange ",
    " brown ", " black ", " white ", " gray ", " grey ", " silver ", " gold ",
)

_LEAD_FILLER_RE = re.compile(
    r"^("
    r"the\s+(character|figure|video\s+game\s+character|image)\s+(depicted\s+in\s+the\s+image\s+)?"
    r"(is\s+)?(a\s+)?(representation\s+of\s+a\s+|reminiscent\s+of\s+(a\s+)?)?|"
    r"this\s+(character|particular\s+portrayal|figure|is)\s+(is\s+)?(a\s+)?|"
    r"the\s+image\s+(depicts|features|shows)\s+(a\s+)?|"
    r"it\s+(appears\s+to\s+be|seems\s+to\s+be)\s+(a\s+)?"
    r")",
    re.IGNORECASE,
)


def _is_generic(s: str) -> bool:
    s_low = s.lower()
    if any(g in s_low for g in _GENERIC_SIGNALS):
        return True
    return False


def _is_content(s: str) -> bool:
    s_low = " " + s.lower() + " "
    return any(c in s_low for c in _CONTENT_SIGNALS)


def _strip_lead(s: str) -> str:
    cleaned = _LEAD_FILLER_RE.sub("", s).strip()
    return cleaned[:1].lower() + cleaned[1:] if cleaned else cleaned


def shorten_caption(caption: str, max_len: int = 140) -> str:
    """Pick the content-bearing sentences from a long auto-caption, drop filler.

    Strategy:
      1. Split into sentences.
      2. Score: prefer sentences with content signals (clothes, colors, body),
         deprioritize generic medium-describing ones.
      3. Strip leading filler ("The character depicted ..." → "...").
      4. Concatenate top-scored sentences in original order until max_len.
    """
    if not caption:
        return ""
    text = caption.strip().replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    sentences = [s.strip() for s in _FIRST_SENTENCE_RE.split(text) if s.strip()]
    if not sentences:
        return ""

    scored: list[tuple[int, int, str]] = []
    for i, s in enumerate(sentences):
        score = 0
        if _is_content(s):
            score += 2
        if _is_generic(s):
            score -= 1
        if 30 <= len(s) <= 220:
            score += 1
        scored.append((-score, i, s))

    chosen_idx = sorted(scored)[: max(2, len(scored) // 2)]
    chosen_in_order = sorted(chosen_idx, key=lambda t: t[1])

    keep: list[str] = []
    total = 0
    for _, _, s in chosen_in_order:
        s2 = _strip_lead(s)
        if not s2 or len(s2) < 12:
            continue
        if total + len(s2) > max_len:
            remaining = max_len - total
            if remaining > 30:
                keep.append(s2[:remaining].rsplit(" ", 1)[0])
            break
        keep.append(s2)
        total += len(s2) + 1
    out = " ".join(keep).strip(" ,.;:")
    if not out:
        # Fallback: just truncate
        out = text[:max_len].rsplit(" ", 1)[0]
    return out


def analyze_skin(path: Path) -> dict | None:
    try:
        skin = load_skin(path)
    except Exception:
        return None
    arr = np.asarray(skin.convert("RGBA"), dtype=np.uint8)
    rgb = arr[..., :3]
    alpha = arr[..., 3]
    valid_mask = ~_UNUSED
    opaque_mask = (alpha >= 128) & valid_mask
    n_valid = int(valid_mask.sum())
    n_opaque = int(opaque_mask.sum())
    if n_opaque == 0:
        return None
    opaque_pixels = rgb[opaque_mask]
    unique_colors = len({tuple(p) for p in opaque_pixels.tolist()})
    return {
        "unique_colors": unique_colors,
        "opaque_ratio": n_opaque / n_valid,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument(
        "--in-meta", type=Path, default=Path("data/metadata.jsonl"),
        help="Input metadata.jsonl path (relative to --root)",
    )
    p.add_argument(
        "--out-meta", type=Path, default=Path("data/metadata_v3.jsonl"),
        help="Output filtered metadata path (relative to --root)",
    )
    p.add_argument("--target", type=int, default=15000, help="Target subset size (best-effort)")
    p.add_argument("--min-caption-len", type=int, default=100)
    p.add_argument("--min-colors", type=int, default=8)
    p.add_argument("--max-colors", type=int, default=200)
    p.add_argument("--min-opaque", type=float, default=0.45)
    p.add_argument("--max-opaque", type=float, default=0.85)
    p.add_argument("--require-classic", action="store_true", default=True)
    p.add_argument("--require-outer", action="store_true", default=True)
    p.add_argument("--limit", type=int, default=0, help="Debug: stop after N input records")
    args = p.parse_args()

    in_path = args.root / args.in_meta
    out_path = args.root / args.out_meta
    raw_root = args.root / "data" / "raw"

    print(f"reading {in_path}")
    records: list[dict] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"  {len(records):,} records")

    if args.limit:
        records = records[: args.limit]
        print(f"  limited to {len(records):,} for debug")

    rejects = Counter()
    kept: list[dict] = []
    cat_counter = Counter()

    for r in tqdm(records, desc="filter"):
        caption = (r.get("caption_auto") or "").strip()
        if len(caption) < args.min_caption_len:
            rejects["short_caption"] += 1
            continue
        if args.require_classic and r.get("model_type") != "classic":
            rejects["non_classic"] += 1
            continue
        if args.require_outer and not r.get("outer_layers"):
            rejects["no_outer"] += 1
            continue

        skin_path = raw_root / r["relpath"].replace("\\", "/")
        info = analyze_skin(skin_path)
        if info is None:
            rejects["unreadable"] += 1
            continue
        if not (args.min_colors <= info["unique_colors"] <= args.max_colors):
            rejects["color_count"] += 1
            continue
        if not (args.min_opaque <= info["opaque_ratio"] <= args.max_opaque):
            rejects["opaque_ratio"] += 1
            continue

        category = detect_category(caption)
        cap_short = shorten_caption(caption)

        r2 = dict(r)
        r2["category_v3"] = category
        r2["caption_short"] = cap_short
        r2["unique_colors"] = info["unique_colors"]
        r2["opaque_ratio"] = round(info["opaque_ratio"], 4)
        kept.append(r2)
        cat_counter[category or "_uncategorized"] += 1

    print()
    print(f"kept {len(kept):,} of {len(records):,} ({100*len(kept)/max(len(records),1):.1f}%)")
    print("rejection reasons:")
    for k, v in rejects.most_common():
        print(f"  {k}: {v:,}")
    print()
    print("category distribution (top 30):")
    for k, v in cat_counter.most_common(30):
        print(f"  {k:20s} {v:,}")

    if args.target and len(kept) > args.target:
        import random
        rng = random.Random(42)
        # Stratified-ish: preserve category distribution
        by_cat: dict[str, list[dict]] = {}
        for r in kept:
            by_cat.setdefault(r.get("category_v3") or "_uncategorized", []).append(r)
        keep_per_cat = {
            c: max(1, int(round(args.target * len(rs) / len(kept))))
            for c, rs in by_cat.items()
        }
        sampled: list[dict] = []
        for c, rs in by_cat.items():
            rng.shuffle(rs)
            sampled.extend(rs[: keep_per_cat[c]])
        # Trim/pad to exact target
        rng.shuffle(sampled)
        kept = sampled[: args.target]
        print(f"\ndownsampled to {len(kept):,} (target {args.target:,})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
