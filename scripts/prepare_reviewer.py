"""Prepare verified CLIP weights and a tokenizer for offline skin reviews."""

import argparse
import json
import shutil
from pathlib import Path

from scripts.prepare_gepo import CLIP_SHA, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/gepo"))
    args = parser.parse_args()
    install(args.clip, args.tokenizer)


def install(clip, tokenizer):
    verify(clip, CLIP_SHA)
    vocab = json.loads((tokenizer / "vocab.json").read_text(encoding="utf-8"))
    if len(vocab) != 49408 or vocab.get("<|endoftext|>") != 49407:
        raise ValueError("Expected CLIP ViT-L tokenizer")
    root = Path("checkpoints/reviewer")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("merges.txt", "vocab.json"):
        dst = root / name
        src = tokenizer / name
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            if name == "vocab.json" and json.loads(dst.read_text(encoding="utf8")) == vocab:
                continue
            raise ValueError(f"Different file already present at {dst}")
        if not dst.exists():
            shutil.copyfile(src, dst)
    weights = root / "clip.safetensors"
    if weights.exists():
        verify(weights, CLIP_SHA)
    else:
        shutil.copyfile(clip, weights)
    print("CLIP reviewer ready", root)


if __name__ == "__main__":
    main()
