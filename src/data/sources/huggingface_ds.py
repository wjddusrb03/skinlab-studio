"""Stream a HuggingFace dataset of Minecraft skins into local raw/ + metadata.jsonl.

Supports any HF dataset whose rows expose:
- an `image` field (PIL Image, bytes, or base64 string)
- an optional caption field (configurable name, defaults to 'text')

Reads parquet files directly via huggingface_hub + pyarrow. We avoid
`datasets.load_dataset` because some popular datasets have a stale schema
declaration that conflicts with their actual parquet columns, breaking the
cast step.

Idempotent: skips rows whose sha256 is already in metadata.
Resumable: just re-run with the same target dir.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from PIL import Image
from tqdm import tqdm

from src.data.dedup import quantized_phash
from src.data.metadata import MetadataStore, SkinRecord, sha256_bytes, utc_now
from src.data.skin_io import has_outer_layer
from src.data.validate import validate_skin


@dataclass
class IngestStats:
    seen: int = 0
    saved: int = 0
    skipped_dup_sha: int = 0
    skipped_dup_phash: int = 0
    skipped_invalid: int = 0
    errors: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "seen": self.seen,
            "saved": self.saved,
            "skipped_dup_sha": self.skipped_dup_sha,
            "skipped_dup_phash": self.skipped_dup_phash,
            "skipped_invalid": self.skipped_invalid,
            "errors": self.errors,
        }


def _coerce_image(value: Any) -> Image.Image:
    """Accept PIL Image / raw bytes / base64 string and return RGBA 64x64-eligible PIL Image."""
    if isinstance(value, Image.Image):
        return value.convert("RGBA")
    if isinstance(value, dict) and "bytes" in value:
        # HF datasets sometimes wrap as {'bytes': ..., 'path': ...}
        return Image.open(io.BytesIO(value["bytes"])).convert("RGBA")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value))).convert("RGBA")
    if isinstance(value, str):
        # base64 (with or without data URL prefix)
        s = value.split(",", 1)[1] if value.startswith("data:") else value
        return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGBA")
    raise TypeError(f"unsupported image field type: {type(value).__name__}")


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _iter_parquet_rows(dataset_name: str, split: str = "train") -> Iterator[dict]:
    """Iterate rows by downloading parquet files one at a time and reading them
    in row-group chunks. Avoids `datasets.load_dataset` schema cast errors.
    """
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi()
    files = api.list_repo_files(repo_id=dataset_name, repo_type="dataset")
    # match common HF parquet layouts: data/<split>-XXXXX-of-YYYYY.parquet
    parquet_files = sorted(
        f for f in files if f.endswith(".parquet") and (f"/{split}-" in f or f.startswith(f"{split}-"))
    )
    if not parquet_files:
        # fallback: any parquet under data/
        parquet_files = sorted(f for f in files if f.endswith(".parquet"))
    if not parquet_files:
        raise RuntimeError(f"no parquet files found in dataset {dataset_name}")

    for fname in parquet_files:
        local = hf_hub_download(repo_id=dataset_name, filename=fname, repo_type="dataset")
        pf = pq.ParquetFile(local)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx)
            for row in table.to_pylist():
                yield row


def _iter_jsonl_zst_rows(dataset_name: str, split: str = "train") -> Iterator[dict]:
    """Iterate rows from .jsonl.zst shards (e.g. neurlang/Minecraft-Skins-Captioned-1M).

    Streams zstd decompression line-by-line so memory stays small even for huge shards.
    """
    import zstandard as zstd
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(repo_id=dataset_name, repo_type="dataset")
    # Match common layouts: <split>/*.jsonl.zst, data/<split>-*.jsonl.zst, or any *.jsonl.zst
    zst_files = sorted(
        f for f in files
        if f.endswith(".jsonl.zst") and (f"/{split}/" in f or f"/{split}-" in f or f.startswith(f"{split}/") or f.startswith(f"{split}-"))
    )
    if not zst_files:
        zst_files = sorted(f for f in files if f.endswith(".jsonl.zst"))
    if not zst_files:
        raise RuntimeError(f"no jsonl.zst files found in dataset {dataset_name}")

    dctx = zstd.ZstdDecompressor()
    for fname in zst_files:
        local = hf_hub_download(repo_id=dataset_name, filename=fname, repo_type="dataset")
        with open(local, "rb") as fp:
            with dctx.stream_reader(fp) as reader:
                buffer = b""
                while True:
                    chunk = reader.read(65536)
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        line = line.strip()
                        if line:
                            yield json.loads(line)
                if buffer.strip():
                    yield json.loads(buffer)


def _iter_dataset_rows(dataset_name: str, split: str = "train") -> Iterator[dict]:
    """Auto-dispatch row iterator based on the dataset's file format on the Hub."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id=dataset_name, repo_type="dataset")
    has_parquet = any(f.endswith(".parquet") for f in files)
    has_zst = any(f.endswith(".jsonl.zst") for f in files)
    if has_parquet:
        yield from _iter_parquet_rows(dataset_name, split)
    elif has_zst:
        yield from _iter_jsonl_zst_rows(dataset_name, split)
    else:
        raise RuntimeError(
            f"no parquet or jsonl.zst files found in dataset {dataset_name}"
        )


def ingest_hf_dataset(
    dataset_name: str,
    output_root: str | Path,
    *,
    image_field: str = "image",
    caption_field: str | None = "text",
    source_id_field: str | None = "hash",
    license_label: str = "unknown",
    split: str = "train",
    limit: int | None = None,
    streaming: bool = True,  # kept for API compat; parquet path always streams row-groups
    row_filter: Callable[[dict], bool] | None = None,
) -> IngestStats:
    """Stream a HF dataset and write skins + metadata to disk.

    Args:
        dataset_name: e.g. "summykai/minecraft-skins-captioned-900k"
        output_root: directory containing data/ subtree (typically project root)
        image_field: column name with image data
        caption_field: column name with caption (or None)
        source_id_field: column name with the dataset's own id (or None to use index)
        license_label: license string to record (e.g. "mit")
        split: dataset split to read
        limit: maximum number of NEW skins to ingest (None = all)
    """
    output_root = Path(output_root)
    source_slug = dataset_name.replace("/", "_")
    raw_dir = output_root / "data" / "raw" / f"hf_{source_slug}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_root / "data" / "metadata.jsonl"
    store = MetadataStore(metadata_path)

    print(f"reading shards from {dataset_name} (split={split})...")
    rows = _iter_dataset_rows(dataset_name, split=split)

    stats = IngestStats()
    pbar = tqdm(desc="ingesting", unit="skin", total=limit)

    for idx, row in enumerate(rows):
        stats.seen += 1
        if row_filter is not None and not row_filter(row):
            continue
        try:
            img = _coerce_image(row[image_field])
        except Exception as e:
            stats.errors += 1
            tqdm.write(f"[{idx}] image decode error: {e}")
            continue

        # Standardize to PNG bytes for hashing
        try:
            png = _png_bytes(img)
        except Exception as e:
            stats.errors += 1
            tqdm.write(f"[{idx}] PNG encode error: {e}")
            continue

        sha = sha256_bytes(png)
        if store.has_sha(sha):
            stats.skipped_dup_sha += 1
            continue

        try:
            phash = quantized_phash(img)
        except Exception as e:
            stats.skipped_invalid += 1
            tqdm.write(f"[{idx}] phash failed: {e}")
            continue

        if store.has_phash(phash):
            stats.skipped_dup_phash += 1
            continue

        result = validate_skin(img)
        if not result.ok:
            stats.skipped_invalid += 1
            continue

        # Save PNG into shard dir based on sha prefix to keep dir sizes manageable.
        shard = raw_dir / sha[:2]
        shard.mkdir(exist_ok=True)
        out_path = shard / f"{sha}.png"
        out_path.write_bytes(png)

        outer = [k for k, v in has_outer_layer(img).items() if v]
        source_id = str(row.get(source_id_field)) if source_id_field else str(idx)
        caption = row.get(caption_field) if caption_field else None

        record = SkinRecord(
            sha256=sha,
            phash=phash,
            source=f"huggingface:{dataset_name}",
            source_id=source_id,
            source_url=f"https://huggingface.co/datasets/{dataset_name}",
            scraped_date=utc_now(),
            license=license_label,
            model_type=result.model_type,
            outer_layers=outer,
            caption_auto=caption if isinstance(caption, str) else None,
            relpath=str(out_path.relative_to(output_root / "data" / "raw")),
        )
        store.append(record)
        stats.saved += 1
        pbar.update(1)

        if limit is not None and stats.saved >= limit:
            break

    pbar.close()
    return stats
