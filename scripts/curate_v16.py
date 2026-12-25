"""Curate metadata_v15 -> metadata_v16 with strict quality filters.

Goal: cut 32K noisy/low-quality skins down to ~3-5K crispest examples,
the foundation for a re-captioning pass. Quality of skins seen during
training is the largest lever for output quality.

Filters (applied in order):
  1. Loadable as 64x64 RGBA (skin_io.load_skin)
  2. Palette size in [PALETTE_MIN, PALETTE_MAX] - rejects gradient noise + 1-color stubs
  3. Base layer (head/body/arms/legs) >= MIN_BASE_COVERAGE opaque
  4. Each base body-part region individually >= MIN_PART_COVERAGE
     (rejects missing limb/decapitated skins)
  5. Content-hash (skin_io quantized_phash) deduplication, keep first

Writes:
  data/metadata_v16.jsonl          - kept records (full original fields + curate_*)
  data/curate_v16_stats.json       - per-stage rejection counts + histograms
  eval/curate_v16_preview/...      - montage of N random survivors + review thumbnail
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from scripts._review_thumb import make_review_thumb
from src.data.dedup import quantized_phash
from src.data.skin_format import get_body_parts
from src.data.skin_io import InvalidSkinError, load_skin

# --- Filter thresholds --------------------------------------------------
# Strict mode (--strict): tighter palette + require outer layers + classic-only
# yields ~5-7K crispest examples for commercial-quality target.

PALETTE_MIN_DEFAULT = 12
PALETTE_MAX_DEFAULT = 90
PALETTE_MIN_STRICT = 16   # rejects flat/stub designs
PALETTE_MAX_STRICT = 65   # rejects gradient/sloppy designs

MIN_BASE_COVERAGE = 0.85   # base layer (head+body+arms+legs) opaque fraction
MIN_PART_COVERAGE = 0.70   # every base body-part individually
ALPHA_THRESHOLD = 16

BASE_PARTS = ("head", "body", "right_arm", "left_arm", "right_leg", "left_leg")

# --- Per-skin feature extraction ----------------------------------------


def _region_coverage(arr: np.ndarray, cuboid) -> float:
    total = 0
    opaque = 0
    for x0, y0, x1, y1 in cuboid.faces().values():
        region = arr[y0:y1, x0:x1, 3]
        total += region.size
        opaque += int(np.sum(region > ALPHA_THRESHOLD))
    if total == 0:
        return 0.0
    return opaque / total


def _palette_size(arr: np.ndarray) -> int:
    # Count unique opaque colors (alpha-aware). Transparent pixels collapse to one.
    mask = arr[..., 3] > ALPHA_THRESHOLD
    if not mask.any():
        return 0
    opaque = arr[mask][:, :3]
    # Pack RGB into uint32 for fast unique
    packed = (opaque[:, 0].astype(np.uint32) << 16) | \
             (opaque[:, 1].astype(np.uint32) << 8) | \
             opaque[:, 2].astype(np.uint32)
    return int(np.unique(packed).size)


def analyze_skin(relpath_str: str, data_root: Path) -> dict:
    """Return a dict with the metrics needed to filter, or {'error': ...}."""
    full = data_root / relpath_str.replace("\\", "/")
    try:
        img = load_skin(full)
    except InvalidSkinError as e:
        return {"relpath": relpath_str, "error": f"invalid: {e}"}
    except FileNotFoundError:
        return {"relpath": relpath_str, "error": "missing file"}
    except Exception as e:
        return {"relpath": relpath_str, "error": f"load: {type(e).__name__}"}

    arr = np.asarray(img)
    parts = get_body_parts("classic")
    part_cov = {name: _region_coverage(arr, parts[name]) for name in BASE_PARTS}
    base_cov = float(np.mean(list(part_cov.values())))
    palette = _palette_size(arr)
    phash = quantized_phash(img)

    return {
        "relpath": relpath_str,
        "palette": palette,
        "base_cov": base_cov,
        "part_cov_min": min(part_cov.values()),
        "phash_v16": phash,
        # part_cov omitted from per-record output (keep stats lean) but used for filter
    }


def _analyze_chunk(args):
    relpaths, data_root_str = args
    data_root = Path(data_root_str)
    return [analyze_skin(p, data_root) for p in relpaths]


# --- Filtering ----------------------------------------------------------


def filter_record(rec: dict, m: dict, seen_hashes: set[str],
                  palette_min: int, palette_max: int,
                  require_outer: bool, classic_only: bool) -> tuple[bool, str]:
    """Return (kept, reason_if_rejected)."""
    if "error" in m:
        return False, f"load:{m['error']}"
    if not (palette_min <= m["palette"] <= palette_max):
        return False, "palette"
    if m["base_cov"] < MIN_BASE_COVERAGE:
        return False, "base_cov"
    if m["part_cov_min"] < MIN_PART_COVERAGE:
        return False, "part_cov"
    if require_outer and not rec.get("outer_layers"):
        return False, "no_outer"
    if classic_only and rec.get("model_type") != "classic":
        return False, "not_classic"
    if m["phash_v16"] in seen_hashes:
        return False, "dedup"
    return True, ""


# --- Preview montage ---------------------------------------------------

from src.data.skin_render import render_montage


def build_preview(kept_paths: list[Path], data_root: Path, out_path: Path,
                  n: int = 50, scale: int = 4) -> Path:
    rng = random.Random(0)
    sample = rng.sample(kept_paths, min(n, len(kept_paths)))
    tiles = []
    for rel in sample:
        try:
            img = load_skin(data_root / rel.replace("\\", "/"))
            tiles.append(render_montage(img, scale=scale, with_outer=True))
        except Exception:
            continue
    if not tiles:
        raise RuntimeError("no preview tiles built")
    tw, th = tiles[0].size
    cols = 10
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGBA", (tw * cols, th * rows), (32, 32, 32, 255))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(t, (c * tw, r * th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


# --- Main ---------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path,
                    default=Path("data/metadata_v15.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/metadata_v16.jsonl"))
    ap.add_argument("--stats", type=Path,
                    default=Path("data/curate_v16_stats.json"))
    ap.add_argument("--preview-dir", type=Path,
                    default=Path("eval/curate_v16_preview"))
    ap.add_argument("--data-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0,
                    help="Process only first N records (0 = all)")
    ap.add_argument("--strict", action="store_true",
                    help="Tighter filters: palette 16-65, require outer layers, classic only")
    ap.add_argument("--palette-min", type=int, default=None)
    ap.add_argument("--palette-max", type=int, default=None)
    args = ap.parse_args()

    if args.strict:
        palette_min = args.palette_min or PALETTE_MIN_STRICT
        palette_max = args.palette_max or PALETTE_MAX_STRICT
        require_outer = True
        classic_only = True
    else:
        palette_min = args.palette_min or PALETTE_MIN_DEFAULT
        palette_max = args.palette_max or PALETTE_MAX_DEFAULT
        require_outer = False
        classic_only = False
    print(f"filter mode: palette={palette_min}-{palette_max} "
          f"require_outer={require_outer} classic_only={classic_only}")

    records = []
    with open(args.inp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
            if args.limit and len(records) >= args.limit:
                break
    print(f"loaded {len(records):,} records from {args.inp}")

    relpaths = [r["relpath"] for r in records]

    # Parallel analyze
    chunks = [relpaths[i:i + args.chunk] for i in range(0, len(relpaths), args.chunk)]
    metrics = [None] * len(records)
    rel_to_idx = {r: i for i, r in enumerate(relpaths)}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_analyze_chunk, (c, str(args.data_root))) for c in chunks]
        for fut in as_completed(futures):
            for m in fut.result():
                idx = rel_to_idx[m["relpath"]]
                metrics[idx] = m
                done += 1
            if done % 2000 == 0 or done == len(records):
                print(f"  analyzed {done:,}/{len(records):,}")

    # Filter pass (serial, needs seen_hashes state)
    seen: set[str] = set()
    kept = []
    rejections = Counter()
    palette_hist = Counter()
    base_cov_hist = Counter()
    for rec, m in zip(records, metrics):
        keep, why = filter_record(rec, m, seen, palette_min, palette_max,
                                   require_outer, classic_only)
        if "palette" in m:
            palette_hist[min(200, m["palette"] // 10 * 10)] += 1
            base_cov_hist[round(m["base_cov"], 1)] += 1
        if keep:
            rec["curate_palette"] = m["palette"]
            rec["curate_base_cov"] = round(m["base_cov"], 3)
            rec["curate_part_cov_min"] = round(m["part_cov_min"], 3)
            seen.add(m["phash_v16"])
            kept.append(rec)
        else:
            rejections[why] += 1

    print(f"\nfiltered: kept {len(kept):,} / {len(records):,} "
          f"({100*len(kept)/len(records):.1f}%)")
    for why, n in rejections.most_common():
        print(f"  rejected {why:18s} {n:6,}")

    # Write outputs
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")

    stats = {
        "input": str(args.inp),
        "input_count": len(records),
        "kept": len(kept),
        "kept_ratio": len(kept) / len(records) if records else 0.0,
        "rejections": dict(rejections),
        "thresholds": {
            "palette_min": palette_min, "palette_max": palette_max,
            "require_outer": require_outer, "classic_only": classic_only,
            "MIN_BASE_COVERAGE": MIN_BASE_COVERAGE,
            "MIN_PART_COVERAGE": MIN_PART_COVERAGE,
        },
        "palette_histogram_bins10": dict(sorted(palette_hist.items())),
        "base_cov_histogram_bins0.1": {f"{k:.1f}": v
                                       for k, v in sorted(base_cov_hist.items())},
    }
    args.stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"wrote {args.stats}")

    # Preview
    if kept:
        preview_path = args.preview_dir / "survivors_montage.png"
        build_preview([r["relpath"] for r in kept], args.data_root, preview_path)
        review = make_review_thumb(preview_path)
        print(f"wrote {preview_path}")
        print(f"wrote {review} (Claude-safe thumbnail)")


if __name__ == "__main__":
    main()
