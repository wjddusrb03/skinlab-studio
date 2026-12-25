"""Summarize local training metadata, without copying captions or individual files."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from src.data.skin_format import uv_masks

TRAITS = {
    "hat": r"\b(?:beanie|hat|cap)\b",
    "glasses": r"\b(?:glasses|eyeglasses|spectacles)\b",
    "skirt": r"\bskirt\b",
    "long_hair": r"\blong(?: \w+){0,3} hair\b",
}


def audit(path, check_pixels=False, arm=None):
    counts = Counter()
    sources = Counter()
    traits = Counter()
    arms = Counter()
    ids = set()
    seen = set()
    images = set()
    raw = (path.parent / "raw").resolve()
    with path.open(encoding="utf-8-sig") as data:
        for line in data:
            item = json.loads(line)
            model = item.get("model_type")
            if arm and model != arm:
                continue
            counts["rows"] += 1
            arms[model or "unknown"] += 1
            sources[item.get("source") or "unknown"] += 1
            text = (item.get("caption_short") or item.get("caption_auto") or "").lower().strip()
            if text:
                seen.add(text)
            else:
                counts["empty_caption"] += 1
            for name, pattern in TRAITS.items():
                if re.search(pattern, text):
                    traits[name] += 1
            if item.get("sha256"):
                ids.add(item["sha256"])
            if not check_pixels:
                continue
            file = (raw / item["relpath"].replace("\\", "/")).resolve()
            if not file.is_relative_to(raw) or not file.is_file():
                counts["missing_or_outside"] += 1
                continue
            try:
                with Image.open(file) as image:
                    if image.size != (64, 64) or model not in ("classic", "slim"):
                        counts["invalid_shape_or_model"] += 1
                        continue
                    a = np.array(image.convert("RGBA"))
            except OSError:
                counts["unreadable"] += 1
                continue
            valid, base = uv_masks(model)
            counts["read"] += 1
            counts["base_alpha_below_255"] += int(np.any(a[base, 3] < 255))
            counts["base_fully_transparent_pixel"] += int(np.any(a[base, 3] == 0))
            counts["unused_visible"] += int(np.any(a[~valid, 3] > 0))
            a[~valid] = 0
            a[a[:, :, 3] == 0] = 0
            images.add(hashlib.sha256(a.tobytes()).digest())
    return dict(
        metadata=path.name,
        counts=counts,
        arms=arms,
        caption_mentions=traits,
        sources=sources,
        distinct_ids=len(ids),
        distinct_captions=len(seen),
        distinct_visible_atlases=len(images) if check_pixels else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metadata", type=Path)
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--arm", choices=["classic", "slim"])
    opt = p.parse_args()
    print(json.dumps(audit(opt.metadata, opt.pixels, opt.arm), indent=2))
