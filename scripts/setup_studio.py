"""Prepare local inference for Skin Lab 6.6. Pass --check for a network-free audit."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from scripts import fetch_cutout65, fetch_pose55
from src.inference.studio_models import CLIP, CLIP_REV, QWEN, QWEN_REV, cached_qwen

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "checkpoints/reviewer"
SHARDS = {
    "model-00001-of-00002.safetensors": "41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8",
    "model-00002-of-00002.safetensors": "365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4",
}
QWEN_FILES = [
    *SHARDS, "chat_template.json", "config.json", "generation_config.json",
    "merges.txt", "model.safetensors.index.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
]


def install_large_models():
    from huggingface_hub import snapshot_download
    from scripts.prepare_reviewer import install

    clip = Path(snapshot_download(
        CLIP, revision=CLIP_REV, allow_patterns=["model.safetensors", "merges.txt", "vocab.json"]
    ))
    install(clip / "model.safetensors", clip)
    snapshot_download(QWEN, revision=QWEN_REV, allow_patterns=QWEN_FILES, max_workers=2)


def check_cutout():
    import onnxruntime as ort

    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime needs CPUExecutionProvider")
    fetch_cutout65.verify(fetch_cutout65.WEIGHTS)
    with fetch_pose55.WEIGHTS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fetch_pose55.SHA256:
            raise ValueError("DWPose checksum mismatch")
    print("OK  Cutout + pose / ONNX Runtime", ort.__version__)


def check_full():
    import torch
    from scripts.prepare_gepo import CLIP_SHA, verify
    from src.inference.studio import BLENDER

    verify(REVIEW / "clip.safetensors", CLIP_SHA)
    vocab = json.loads((REVIEW / "vocab.json").read_text(encoding="utf8"))
    if len(vocab) != 49408 or not (REVIEW / "merges.txt").stat().st_size:
        raise ValueError("Check the CLIP tokenizer")
    folder = cached_qwen()
    if not folder or any(not (folder / f).is_file() for f in QWEN_FILES):
        raise FileNotFoundError("Missing Qwen snapshot. Run python -m scripts.setup_studio --full")
    for name, digest in SHARDS.items():
        verify(folder / name, digest)
    print("OK  CLIP + Qwen weights")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Full mode needs CUDA and bfloat16 support. Try --only for cutouts.")
    print("OK  CUDA /", torch.cuda.get_device_name())
    if not BLENDER.is_file():
        raise FileNotFoundError("Set SKIN_BLENDER to the full path of your Blender executable")
    print("OK  Blender executable found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include CLIP, Qwen, CUDA and Blender checks")
    parser.add_argument("--check", action="store_true", help="Do not download any files")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the repository root")
    if not args.check:
        fetch_cutout65.install()
        subprocess.run([sys.executable, "-m", "scripts.fetch_pose55"], check=True)
    check_cutout()
    if args.full:
        if not args.check:
            install_large_models()
        check_full()


if __name__ == "__main__":
    main()
