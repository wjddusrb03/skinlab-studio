"""CLI: ingest a HuggingFace skin dataset into data/raw + data/metadata.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.sources.huggingface_ds import ingest_hf_dataset


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest a HuggingFace Minecraft skin dataset")
    p.add_argument("dataset", help="HF dataset name, e.g. summykai/minecraft-skins-captioned-900k")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Project root (default cwd)")
    p.add_argument("--image-field", default="image")
    p.add_argument("--caption-field", default="text")
    p.add_argument("--id-field", default="hash")
    p.add_argument("--license", default="unknown", help="License label to record (e.g. mit)")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=None, help="Max NEW skins to save")
    p.add_argument("--no-streaming", action="store_true", help="Disable HF streaming mode")
    args = p.parse_args()

    stats = ingest_hf_dataset(
        dataset_name=args.dataset,
        output_root=args.root,
        image_field=args.image_field,
        caption_field=args.caption_field,
        source_id_field=args.id_field,
        license_label=args.license,
        split=args.split,
        limit=args.limit,
        streaming=not args.no_streaming,
    )
    print(json.dumps(stats.as_dict(), indent=2))


if __name__ == "__main__":
    main()
