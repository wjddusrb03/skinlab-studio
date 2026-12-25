"""SD 1.5 v4 inference with optional IP-Adapter reference image conditioning.

Adds support for "reference image -> skin" workflows on top of the v4 SD 1.5
pipeline. Uses pre-trained `h94/IP-Adapter` weights (no extra training needed).

Reference image examples that work well:
  - anime character art (style transferred to a Minecraft skin)
  - animal photos (color/silhouette inspires skin design)
  - other Minecraft skins (close-cousin variations)
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from src.training.preprocess import (
    TRAIN_RESOLUTION,
    TRIGGER_PROMPT,
    apply_uv_mask,
    downscale_from_inference,
)


def load_sd15_v4_pipeline_with_ipadapter(
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    pixel_art_lora: str | None = None,
    pixel_art_weight_name: str | None = None,
    pixel_art_scale: float = 1.0,
    lora_dir: str | Path | None = None,
    ip_adapter_repo: str = "h94/IP-Adapter",
    ip_adapter_subfolder: str = "models",
    ip_adapter_weight_name: str = "ip-adapter_sd15.bin",
    ip_adapter_scale: float = 0.6,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load SD 1.5 + (optional pixel-art LoRA) + (our v4 LoRA) + IP-Adapter."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from peft import PeftModel

    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        safety_checker=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Pixel-art LoRA fuse (optional)
    if pixel_art_lora is not None:
        load_kwargs: dict = {}
        if pixel_art_weight_name:
            load_kwargs["weight_name"] = pixel_art_weight_name
        try:
            pipe.load_lora_weights(pixel_art_lora, **load_kwargs)
            pipe.fuse_lora(lora_scale=pixel_art_scale)
            pipe.unload_lora_weights()
        except Exception as e:
            print(f"[infer] pixel-art LoRA fuse failed ({e}); continuing without it")

    # Our trained LoRA via PEFT
    if lora_dir is not None:
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(lora_dir))

    # IP-Adapter
    pipe.load_ip_adapter(
        ip_adapter_repo,
        subfolder=ip_adapter_subfolder,
        weight_name=ip_adapter_weight_name,
    )
    pipe.set_ip_adapter_scale(ip_adapter_scale)

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_skin_with_reference(
    pipe,
    prompt: str,
    reference_image: Image.Image | str | Path,
    *,
    seed: int = 0,
    num_inference_steps: int = 25,
    guidance_scale: float = 7.0,
    resolution: int = TRAIN_RESOLUTION,
    add_trigger: bool = True,
    category: str | None = None,
    negative_prompt: str | None = "blurry, photo, realistic, smooth shading, anti-aliased",
    ip_adapter_scale: float | None = None,
) -> Image.Image:
    """Generate a 64x64 skin guided by both a text prompt AND a reference image."""
    if not isinstance(reference_image, Image.Image):
        reference_image = Image.open(reference_image).convert("RGB")

    parts: list[str] = []
    if add_trigger:
        parts.append(TRIGGER_PROMPT)
    if category:
        parts.append(category)
    if prompt:
        parts.append(prompt)
    full_prompt = ", ".join(parts) if parts else TRIGGER_PROMPT

    if ip_adapter_scale is not None:
        pipe.set_ip_adapter_scale(ip_adapter_scale)

    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
    with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
        out = pipe(
            full_prompt,
            ip_adapter_image=reference_image,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=resolution,
            width=resolution,
            generator=generator,
        ).images[0]

    skin64 = downscale_from_inference(out)
    skin64 = apply_uv_mask(skin64)
    return skin64
