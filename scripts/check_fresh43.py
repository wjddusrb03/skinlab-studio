"""Reject exact reuse before a new evaluation. Flag small pixel changes for manual review."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image, ImageOps


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def signature(path, title="", name=""):
    with Image.open(path) as f:
        im = ImageOps.exif_transpose(f).convert("RGBA")
        box = im.getbbox()
        if not box:
            raise ValueError("Transparent input")
        im = im.crop(box)
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.getchannel("A"))
        pixels = hashlib.sha256(str(bg.size).encode() + bg.tobytes()).hexdigest()
        thumb = bg.resize((24, 24)).tobytes()
    return dict(
        title=title,
        name=name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        pixels=pixels,
        thumb=base64.b64encode(thumb).decode("ascii"),
    )


def compare(candidate, previous):
    def thumb(rec):
        return np.frombuffer(base64.b64decode(rec["thumb"]), dtype=np.uint8).astype(float)

    vector = thumb(candidate)
    warnings = []
    for old in previous:
        if candidate["sha256"] == old["sha256"] or candidate["pixels"] == old["pixels"]:
            return "same picture", old["id"]
        if normalize(candidate["title"]) and normalize(candidate["title"]) == normalize(
            old["title"]
        ):
            return "same series", old["id"]
        if np.mean(abs(vector - thumb(old))) < 6:
            warnings.append(old["id"])
    return ("check similar images", warnings) if warnings else None


def scan(root, previous):
    local = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".webp", ".png", ""}:
            continue
        rec = signature(path)
        hit = compare(rec, previous + local)
        if hit:
            raise ValueError(f"{path.name}: {hit}")
        local.append(dict(rec, id=path.name))
    if not local:
        raise ValueError("No inputs")
    return len(local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--history", type=Path, default=Path("generated/SkinLab_4_3_DMM_21_30/history.json")
    )
    args = parser.parse_args()
    records = json.loads(args.history.read_bytes())
    count = scan(args.folder, records)
    print(
        f"Screened {count} pictures against {len(records)} records. Check series and character identities separately."
    )


if __name__ == "__main__":
    main()
