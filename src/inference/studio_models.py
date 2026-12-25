"""Locations of the frozen 6.6 models. Never make a network request on import."""

from pathlib import Path

QWEN = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
CLIP = "openai/clip-vit-large-patch14"
CLIP_REV = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def cached_qwen():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    index = try_to_load_from_cache(QWEN, "model.safetensors.index.json", revision=QWEN_REV)
    return Path(index).parent if isinstance(index, str) else None
