"""Perceptual hash for skin deduplication.

Standard image perceptual hashes (pHash, dHash) work on natural images by
downscaling and comparing brightness gradients. For 64x64 skins with hard
pixel edges and large transparent regions, that's noisy.

Strategy: hash the entire 64x64 RGBA texture as a packed string of nibbles
(quantized RGBA -> 4 bits per channel). This is essentially a content hash
that's tolerant to alpha-channel noise but catches near-identical skins.
For a softer "near-duplicate" check, the dHash variant on the rendered
front view is also provided.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def quantized_phash(skin: Image.Image, bits_per_channel: int = 4) -> str:
    """Hex string from per-pixel RGBA quantized to N bits per channel."""
    if skin.size != (64, 64):
        raise ValueError(f"expected 64x64, got {skin.size}")
    if skin.mode != "RGBA":
        skin = skin.convert("RGBA")
    arr = np.asarray(skin, dtype=np.uint8)
    shift = 8 - bits_per_channel
    quant = arr >> shift  # values 0..(2^bits - 1)
    # Treat fully-transparent pixels as a single canonical "0" so different RGB under alpha=0
    # don't break the hash (Minecraft renderers ignore those pixels anyway).
    fully_transparent = quant[..., 3] == 0
    quant[fully_transparent] = 0
    flat = quant.reshape(-1).tobytes()
    import hashlib
    return hashlib.sha1(flat).hexdigest()


def dhash_front(rendered_front: Image.Image, hash_size: int = 8) -> str:
    """Difference-hash for a rendered front view image.

    Use to flag near-duplicates that differ in tiny pixel-level noise but look the same.
    """
    img = rendered_front.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(img)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    width = (hash_size * hash_size + 3) // 4
    return f"{value:0{width}x}"


def hamming(h1: str, h2: str) -> int:
    """Hamming distance between two equal-length hex strings."""
    if len(h1) != len(h2):
        raise ValueError("hash length mismatch")
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")
