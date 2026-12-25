"""Shared PNG contract for pa_v2, external generators and imported skins."""

import numpy as np
from PIL import Image

from src.data.skin_format import BASE_PARTS, ModelType, get_body_parts, uv_masks
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry
from src.training.preprocess import apply_uv_mask, chroma_key_decode


def decode_atlas(
    image: Image.Image, model: ModelType = "classic", sampling: str = "nearest"
) -> Image.Image:
    """Decode a generated RGB atlas. Never chroma-key user-supplied RGBA."""
    if sampling not in ("nearest", "median"):
        raise ValueError("sampling must be nearest or median")
    rgb = image.convert("RGB")
    if sampling == "median":
        w, h = rgb.size
        if w != h or w % 64:
            raise ValueError("Median sampling needs a square multiple of 64")
        cell = w // 64
        blocks = np.asarray(rgb).reshape(64, cell, 64, cell, 3)
        rgb = Image.fromarray(np.median(blocks, axis=(1, 3)).astype("uint8"))
    else:
        rgb = rgb.resize((64, 64), Image.Resampling.NEAREST)
    # On the base keep purples such as #CC33CC. In mostly empty overlays,
    # the wider historical threshold suppresses magenta edge bleed.
    _, base = uv_masks(model)
    decoded = np.array(chroma_key_decode(rgb, tolerance=64))
    decoded[base] = np.asarray(chroma_key_decode(rgb, tolerance=32))[base]
    return apply_uv_mask(Image.fromarray(decoded), model)


def _fill_base(arr, model):
    """Nearest visible pixel on this face, then part, then any base face."""
    _, base = uv_masks(model)
    opaque = (arr[..., 3] > 0) & base
    if not opaque.any():
        raise ValueError("No visible base pixels to repair")
    if not opaque[base].all():
        parts = get_body_parts(model)
        for name in BASE_PARTS:
            faces = list(parts[name].faces().values())
            part = np.zeros_like(base)
            for x, y, u, v in faces:
                part[y:v, x:u] = True
            for x, y, u, v in faces:
                region = opaque[y:v, x:u]
                if region.all():
                    continue
                holes = np.argwhere(~region) + (y, x)
                sources = np.argwhere(region) + (y, x)
                if not len(sources):
                    sources = np.argwhere(part & opaque)
                if not len(sources):
                    sources = np.argwhere(opaque)
                dist = ((holes[:, None] - sources) ** 2).sum(axis=2)
                nearest = sources[dist.argmin(axis=1)]
                arr[tuple(holes.T)] = arr[tuple(nearest.T)]
    arr[base, 3] = 255


def filter_shells(image, model="classic", policy="preserve"):
    """Remove only chosen overlays before palette fitting. Opt-in for generated atlases."""
    if policy not in ("preserve", "base", "auto"):
        raise ValueError("Unknown shell policy")
    valid, base = uv_masks(model)
    if image.size != (64, 64):
        raise ValueError("Expected a 64x64 skin")
    if policy == "preserve":
        return image
    arr = np.array(image.convert("RGBA"))
    if policy == "base":
        arr[valid & ~base] = 0
    else:
        parts = get_body_parts(model)
        for names in (
            ("hat",),
            ("jacket", "left_sleeve", "right_sleeve"),
            ("left_pants", "right_pants"),
        ):
            mask = np.zeros_like(valid)
            for name in names:
                for x, y, u, v in parts[name].faces().values():
                    mask[y:v, x:u] = True
            if (arr[mask, 3] >= 250).mean() >= 0.80:
                arr[mask] = 0
    return Image.fromarray(arr)


def finish_skin(
    image: Image.Image,
    *,
    model: ModelType = "classic",
    colors: int = 32,
    symmetry: float = 0.0,
    parts=None,
) -> Image.Image:
    """Retain intentional outer alpha, repair holes, blend RGB, then limit palette."""
    if not 0 <= colors <= 256:
        raise ValueError("Expected 0–256 colors")
    arr = np.array(apply_uv_mask(image, model))
    _fill_base(arr, model)
    arr[arr[..., 3] == 0] = 0
    skin = Image.fromarray(arr)
    if symmetry:
        skin = enforce_symmetry(skin, strength=symmetry, model_type=model, parts=parts)
    return quantize_skin(skin, colors) if colors else skin


def audit(image: Image.Image, model: ModelType = "classic") -> dict[str, int]:
    if image.size != (64, 64):
        raise ValueError("Expected a 64×64 PNG")
    arr = np.asarray(image.convert("RGBA"))
    valid, base = uv_masks(model)
    a = arr[..., 3]
    return {
        "colors": len(np.unique(arr[valid & (a > 0), :3], axis=0)),
        "base_gaps": int((base & (a < 255)).sum()),
        "unused": int((~valid & (a > 0)).sum()),
        "partial_outer": int((valid & ~base & (a > 0) & (a < 255)).sum()),
    }
