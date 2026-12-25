"""SDXL masked sampling and exact pixel locks on Minecraft UV faces."""

import numpy as np
from PIL import Image

from src.data.skin_arms import convert_arms
from src.data.skin_format import get_body_parts, uv_masks
from src.inference.finish import audit, decode_atlas, finish_skin
from src.training.preprocess import TRIGGER_PROMPT, upscale_for_training

REGIONS = {
    "face": ("head", "hat"),
    "head": ("head", "hat"),
    "coat": ("body", "jacket", "left_arm", "left_sleeve", "right_arm", "right_sleeve"),
    "legs": ("left_leg", "left_pants", "right_leg", "right_pants"),
}


def region_mask(region, arm="classic"):
    uv_masks(arm)
    if region not in REGIONS:
        raise ValueError("Unknown editing region")
    parts = get_body_parts(arm)
    mask = np.zeros((64, 64), dtype=bool)
    for part in REGIONS[region]:
        for side, (x, y, u, v) in parts[part].faces().items():
            if region != "face" or side == "front":
                mask[y:v, x:u] = True
    return mask


def validate_skin(image, arm):
    result = audit(image, arm)
    if result["base_gaps"] or result["unused"]:
        raise ValueError("먼저 검사 탭에서 팔 형태를 확인하고 UV 보정을 적용해 주세요.")


def combine(original, proposal, region, arm="classic"):
    validate_skin(original, arm)
    validate_skin(proposal, arm)
    mask = region_mask(region, arm)
    old = np.array(original.convert("RGBA"))
    result = old.copy()
    result[mask] = np.asarray(proposal.convert("RGBA"))[mask]
    return Image.fromarray(result)


def changes(original, result, region, arm="classic"):
    changed = np.any(
        np.asarray(original.convert("RGBA")) != np.asarray(result.convert("RGBA")), axis=-1
    )
    mask = region_mask(region, arm)
    if np.any(changed & ~mask):
        raise ValueError("Protected pixels changed")
    return int(changed.sum())


def inpaint(
    pipe, image, text, region, seed, strength=0.82, reference=None, ref_scale=0.4, *, arm="classic"
):
    """Sample in Classic coordinates, then enforce the source atlas pixel lock."""
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline

    validate_skin(image, arm)
    source = image
    image = convert_arms(source, arm, "classic")
    if not text.strip() or not 0.3 <= strength <= 1:
        raise ValueError("Check prompt and strength")
    mask = (
        Image.fromarray(region_mask(region))
        .convert("L")
        .resize((768, 768), Image.Resampling.NEAREST)
    )
    shared = {
        k: getattr(pipe, k)
        for k in (
            "vae",
            "text_encoder",
            "text_encoder_2",
            "tokenizer",
            "tokenizer_2",
            "unet",
            "image_encoder",
            "feature_extractor",
        )
    }
    painter = StableDiffusionXLInpaintPipeline(
        **shared,
        scheduler=type(pipe.scheduler).from_config(pipe.scheduler.config),
        add_watermarker=False,
    )
    painter.set_progress_bar_config(disable=True)
    kwargs = {}
    if pipe.image_encoder is not None:
        pipe.set_ip_adapter_scale(ref_scale if reference is not None else 0.0)
        kwargs["ip_adapter_image"] = (
            reference if reference is not None else Image.new("RGB", (256, 256), "gray")
        )
    elif reference is not None:
        raise ValueError("IP-Adapter is required for a reference")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        atlas = painter(
            prompt=f"{TRIGGER_PROMPT}, {text.strip()}",
            image=upscale_for_training(image, 768),
            mask_image=mask,
            width=768,
            height=768,
            strength=strength,
            negative_prompt="blurry, photo, realistic, smooth shading, anti-aliased",
            generator=torch.Generator(device="cuda").manual_seed(seed),
            guidance_scale=7.0,
            num_inference_steps=28,
            **kwargs,
        ).images[0]
    proposed = finish_skin(decode_atlas(atlas), colors=32, symmetry=0.0)
    return combine(source, convert_arms(proposed, "classic", arm), region, arm)
