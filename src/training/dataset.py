"""PyTorch dataset over the local skin metadata.jsonl + raw/ tree.

Each item yields:
- pixel_values: (4, 64, 64) RGBA tensor in [-1, 1] (matching diffusers convention for the
  RGB channels; alpha is in [0, 1])
- caption: str
- model_type: 'classic' | 'slim'
- has_outer: dict[str, bool]

Two convenience views:
- `SkinDataset` — base 64x64 dataset
- `SkinUpscaledDataset` — same data but resized to a target size (e.g. 256, 512) using
  NEAREST. Useful when fine-tuning models that work at higher native resolutions.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.skin_io import has_outer_layer, load_skin


@dataclass
class SkinSample:
    pixel_values: torch.Tensor  # (4, H, W)
    caption: str
    model_type: str
    sha256: str


def _to_tensor(img: Image.Image) -> torch.Tensor:
    """RGBA PIL -> (4, H, W) float tensor.

    RGB channels normalized to [-1, 1] (diffusers convention).
    Alpha channel in [0, 1].
    """
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32)  # H, W, 4
    arr = arr / 255.0
    rgb = arr[..., :3] * 2.0 - 1.0
    alpha = arr[..., 3:4]
    out = np.concatenate([rgb, alpha], axis=-1)
    return torch.from_numpy(out).permute(2, 0, 1).contiguous()


class SkinDataset(Dataset):
    """Dataset reading skins listed in metadata.jsonl.

    Args:
        root: project root containing data/raw/ and data/metadata.jsonl
        target_size: resize skin to (target_size, target_size). Default 64 (no resize).
            Resize uses NEAREST to preserve pixel hardness.
        require_outer: if True, only keep skins with at least one outer-layer part visible
            (encourages model to learn 3D-effect skins).
        caption_max_chars: truncate caption_auto to this many chars (None = no truncation).
        model_filter: optional 'classic' or 'slim' to filter by model type.
        caption_transform: optional fn(str) -> str (e.g., for prompt augmentation).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        target_size: int = 64,
        require_outer: bool = False,
        caption_max_chars: int | None = 200,
        model_filter: str | None = None,
        caption_transform: Callable[[str], str] | None = None,
    ):
        self.root = Path(root)
        self.target_size = target_size
        self.caption_max_chars = caption_max_chars
        self.caption_transform = caption_transform

        metadata_path = self.root / "data" / "metadata.jsonl"
        raw_root = self.root / "data" / "raw"

        records: list[dict] = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if model_filter and r.get("model_type") != model_filter:
                    continue
                if require_outer and not r.get("outer_layers"):
                    continue
                # Resolve relpath to absolute
                relpath = r["relpath"].replace("\\", "/")
                r["_abspath"] = str(raw_root / relpath)
                records.append(r)

        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> SkinSample:
        r = self.records[idx]
        img = load_skin(r["_abspath"])
        if self.target_size != 64:
            img = img.resize((self.target_size, self.target_size), Image.NEAREST)
        caption = r.get("caption_auto") or ""
        if self.caption_max_chars and len(caption) > self.caption_max_chars:
            caption = caption[: self.caption_max_chars].rsplit(" ", 1)[0] + "..."
        if self.caption_transform:
            caption = self.caption_transform(caption)
        return SkinSample(
            pixel_values=_to_tensor(img),
            caption=caption,
            model_type=r.get("model_type", "classic"),
            sha256=r["sha256"],
        )


def collate_skins(batch: list[SkinSample]) -> dict[str, torch.Tensor | list[str]]:
    return {
        "pixel_values": torch.stack([s.pixel_values for s in batch]),
        "captions": [s.caption for s in batch],
        "model_types": [s.model_type for s in batch],
        "sha256": [s.sha256 for s in batch],
    }
