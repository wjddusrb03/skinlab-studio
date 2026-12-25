"""Assemble a local inference-only package from the two official safetensors files."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

UNET_SHA = "7674a690e80cbbc214e18744918db2062b7914fb9a906d35d0517a8c81095436"
CLIP_SHA = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"


def verify(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unet", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/gepo"))
    args = parser.parse_args()
    verify(args.unet, UNET_SHA)
    verify(args.clip, CLIP_SHA)
    vocab = json.loads((args.tokenizer / "vocab.json").read_text(encoding="utf-8"))
    if len(vocab) != 49408 or vocab.get("<|endoftext|>") != 49407:
        raise ValueError("Expected CLIP ViT-L tokenizer")
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.unet, args.out / "gepo.safetensors")
    with safe_open(args.clip, framework="pt") as clip:
        weights = {
            key: clip.get_tensor(key).contiguous()
            for key in clip.keys()
            if key.startswith("text_model.") and not key.endswith(".position_ids")
        }
        save_file(weights, args.out / "text.safetensors")
    for file in ("merges.txt", "vocab.json"):
        shutil.copyfile(args.tokenizer / file, args.out / file)
    print("Verified Gepo + CLIP, saved offline bundle:", args.out)


if __name__ == "__main__":
    main()
