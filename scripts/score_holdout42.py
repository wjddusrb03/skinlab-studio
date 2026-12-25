"""Score blinded appearance observations. No models, images, or generated artwork needed."""

import argparse
import colorsys
import json
import math
from collections import Counter
from pathlib import Path

from scripts.score_reference41 import consensus, evaluate


def family(hx):
    """Coarse predefined HSV bins for diagnostics, independent of the captions."""
    r, g, b = bytes.fromhex(hx[1:])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360
    if v < 46 or (v < 69 and s < 0.28):
        return "black"
    if s < 0.105:
        return "white" if v >= 210 else "gray"
    if s < 0.19 and v < 178:
        return "gray"
    if s < 0.18 and v >= 215 and 30 <= h <= 78:
        return "beige"
    if s < 0.16 and v >= 218:
        return "white"
    if 13 <= h < 52 and v < 171:
        return "brown"
    if 16 <= h < 54 and v >= 171 and s < 0.45:
        return "beige"
    if h >= 318 or h < 16:
        if (v > 185 and s < 0.55) or (h < 345 and h >= 318 and v > 148):
            return "pink"
        return "red"
    if h < 39:
        return "orange"
    if h < 69:
        return "yellow"
    if h < 175:
        return "green"
    if h < 253:
        return "blue"
    return "purple"


FLAGS = ("glasses", "full", "tie", "short", "skirt")
COMMON = ("hair", "top", "both", *FLAGS)


def reference(votes):
    """Each assessor provides two color families, followed by five y/n/x fields."""
    parts = [a.split() for a in votes]
    if len(parts) != 3 or any(len(a) != 7 or a[2] == "x" for a in parts):
        raise ValueError("Three annotations with eyewear labels required")
    if any(len(v.split("/")) > 2 for a in parts for v in a[:2]):
        raise ValueError("At most two colors for each appearance field")
    ref = consensus([" ".join(a[:3]) for a in parts])
    for i, k in enumerate(FLAGS, 2):
        values = Counter(a[i] for a in parts)
        if set(values) - {"y", "n", "x"}:
            raise ValueError("Use y, n or x")
        ref[k] = True if values["y"] >= 2 else False if values["n"] >= 2 else None
    return ref


def design_matches(d, full, ref):
    colors = {k: family(d[k]) for k in ("hair", "top")} if d else {}
    found = {k: colors.get(k) in ref[k] if ref[k] else None for k in ("hair", "top")}
    found["both"] = all(found.values()) if None not in found.values() else None
    for key in FLAGS:
        guess = full if key == "full" else d.get(key)
        found[key] = guess == ref[key] if ref[key] is not None else None
    return {"families": colors, "matches": found}


def classify(row):
    ref = reference(row["labels"])
    info = row.get("info", {})
    text = evaluate({k: info.get(k, "") for k in ("hair", "top", "headwear", "accessory")}, ref)
    if not info:
        text["matches"]["glasses"] = False
    out = {"code": row["code"], "rank": row["rank"], "reference": ref, "caption": text}
    for key, frame in (("v41", info.get("framing")), ("v42", row.get("framing"))):
        out[key] = design_matches(row.get(key, {}), frame == "full" if frame else None, ref)
    return out


def total(rows, stage, key, flag=None):
    values = [r[stage]["matches"][key] for r in rows if flag is None or r["reference"][key] is flag]
    return [values.count(True), len(values) - values.count(None)]


def metrics(rows):
    out = {}
    for stage in ("caption", "v41", "v42"):
        keys = ("hair", "top", "both", "both_first", "glasses") if stage == "caption" else COMMON
        counts = {k: total(rows, stage, k) for k in keys}
        for attr in FLAGS:
            if attr in keys:
                for flag in (True, False):
                    counts[attr + ("_present" if flag else "_absent")] = total(
                        rows, stage, attr, flag
                    )
        out[stage] = counts
    return out


def wilson(hits, n):
    if n == 0:
        return None
    p = hits / n
    z = 1.95996398454
    mid = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (mid + t * margin) / (1 + z * z / n), 2) for t in (-1, 1)]


def summarize(items):
    if len({r["code"] for r in items}) != len(items):
        raise ValueError("Duplicate code")
    rows = [classify(i) for i in items]
    fresh = [r for r in rows if 11 <= r["rank"] <= 20]
    dev = [r for r in rows if r["rank"] == 0]
    if (
        Counter(r["rank"] for r in fresh) != Counter({r: 5 for r in range(11, 21)})
        or len(dev) != 6
        or len(items) != 56
    ):
        raise ValueError("Need 10 groups of 5 plus six controls")
    if len({r["sha256"] for r in items}) != len(items):
        raise ValueError("Duplicate input hash")
    result = dict(
        holdout=metrics(fresh),
        development=metrics(dev),
        titles={str(t): metrics([r for r in fresh if r["rank"] == t]) for t in range(11, 21)},
    )
    result["caption_interval"] = wilson(*result["holdout"]["caption"]["both"])
    result["shifts"] = {}
    for key in COMMON:
        pairs = [(r["v41"]["matches"][key], r["v42"]["matches"][key]) for r in fresh]
        result["shifts"][key] = dict(
            gained=pairs.count((False, True)),
            lost=pairs.count((True, False)),
            unchanged=pairs.count((True, True)) + pairs.count((False, False)),
        )
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    report, _ = summarize(json.loads(args.observations.read_bytes()))
    if args.check and report != json.loads(args.check.read_bytes()):
        raise ValueError("Summary mismatch")
    print(json.dumps({k: report[k] for k in ("holdout", "development", "shifts")}, indent=1))


if __name__ == "__main__":
    main()
