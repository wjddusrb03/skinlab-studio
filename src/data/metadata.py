"""Metadata schema and JSONL store for collected skins.

A single record describes one skin: where it came from, what license it has,
detected properties (model type, outer layers), and any text tags or captions.
This is the canonical source of truth for the dataset and the basis for
license-based filtering when we move from research to commercial use.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


@dataclass
class SkinRecord:
    sha256: str
    phash: str
    source: str
    source_id: str
    source_url: str | None
    scraped_date: str
    license: str  # 'cc0', 'cc-by', 'unknown', 'mojang_eula', 'synthetic', etc.
    model_type: str  # 'classic' or 'slim'
    outer_layers: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    title: str | None = None
    author: str | None = None
    caption_auto: str | None = None
    relpath: str = ""  # path relative to data/raw/ for the skin PNG

    def to_jsonl(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MetadataStore:
    """Append-only JSONL store. Indexes by sha256 and phash for dedup queries."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._sha_index: set[str] = set()
        self._phash_index: set[str] = set()
        self._load_index()

    def _load_index(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "sha256" in obj:
                    self._sha_index.add(obj["sha256"])
                if "phash" in obj:
                    self._phash_index.add(obj["phash"])

    def has_sha(self, sha: str) -> bool:
        return sha in self._sha_index

    def has_phash(self, phash: str) -> bool:
        return phash in self._phash_index

    def append(self, record: SkinRecord) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(record.to_jsonl() + "\n")
        self._sha_index.add(record.sha256)
        self._phash_index.add(record.phash)

    def __len__(self) -> int:
        return len(self._sha_index)

    def iter_records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
