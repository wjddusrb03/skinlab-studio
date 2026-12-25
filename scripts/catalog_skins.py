"""Inspect every original atlas once. Cache clean Classic examples locally for experiments."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

from src.data.skin_format import uv_masks


def read_one(raw, row):
    model = row.get("model_type")
    if model not in ("classic", "slim"):
        return "model", None
    try:
        path = (raw / row["relpath"].replace("\\", "/")).resolve()
        if not path.is_relative_to(raw) or not path.is_file():
            return "missing", None
        with Image.open(path) as image:
            if image.size != (64, 64):
                return "size", None
            arr = np.array(image.convert("RGBA"))
    except (OSError, ValueError, KeyError):
        return "invalid", None
    valid, base = uv_masks(model)
    flags = {
        "read": 1,
        "base_gap": int(np.any(arr[base, 3] == 0)),
        "base_nonopaque": int(np.any(arr[base, 3] != 255)),
        "outside": int(np.any(arr[~valid, 3] > 0)),
    }
    if flags["base_nonopaque"] or model != "classic" or row.get("license") != "mit":
        return flags, None
    arr[~valid] = 0
    arr[arr[:, :, 3] == 0] = 0
    return flags, arr


def catalog(metadata, out):
    raw = (metadata.parent / "raw").resolve()
    out.mkdir(exist_ok=False, parents=True)
    stats = Counter()
    arms = Counter()
    hashes = set()
    with (
        metadata.open(encoding="utf-8-sig") as stream,
        (out / "records.jsonl").open("w", encoding="utf-8") as index,
        (out / "atlases.rgba").open("wb") as cache,
        ThreadPoolExecutor(max_workers=6) as executor,
    ):
        from itertools import batched

        for batch in batched(stream, 512):
            rows = [json.loads(line) for line in batch]
            for row, (status, arr) in zip(
                rows, executor.map(lambda r: read_one(raw, r), rows), strict=True
            ):
                stats["rows"] += 1
                arms[row.get("model_type", "unknown")] += 1
                if isinstance(status, str):
                    stats[status] += 1
                    continue
                stats.update(status)
                if arr is None:
                    continue
                key = hashlib.sha256(arr.tobytes()).hexdigest()
                if key in hashes:
                    stats["duplicate"] += 1
                    continue
                hashes.add(key)
                record = dict(
                    index=len(hashes) - 1,
                    digest=key,
                    sha256=row.get("sha256"),
                    source=row["source"],
                    license=row["license"],
                    caption=(row.get("caption_short") or row.get("caption_auto") or "")[:320],
                )
                cache.write(arr.tobytes())
                index.write(json.dumps(record) + "\n")
            if stats["rows"] % 8192 == 0:
                print(stats["rows"], len(hashes), flush=True)
    result = dict(counts=stats, arms=arms, cached=len(hashes))
    (out / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metadata", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    print(catalog(opt.metadata, opt.out))
