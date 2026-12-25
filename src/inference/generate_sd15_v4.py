"""SD 1.5 v4 inference: base + pixel-art SD1.5 LoRA fused + our v4 LoRA.

Mirrors the training stack so inference distribution matches what the model
saw during training.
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


def load_sd15_v4_pipeline(
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    pixel_art_lora: str | None = "kohbanye/pixel-art-style",
    pixel_art_weight_name: str | None = None,
    pixel_art_scale: float = 1.0,
    lora_dir: str | Path | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from peft import PeftModel

    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        safety_checker=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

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

    if lora_dir is not None:
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(lora_dir))

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_skin_sd15_v4(
    pipe,
    prompt: str,
    *,
    seed: int = 0,
    num_inference_steps: int = 25,
    guidance_scale: float = 7.0,
    resolution: int = TRAIN_RESOLUTION,
    add_trigger: bool = True,
    category: str | None = None,
    negative_prompt: str | None = "blurry, photo, realistic, smooth shading, anti-aliased",
) -> Image.Image:
    parts: list[str] = []
    if add_trigger:
        parts.append(TRIGGER_PROMPT)
    if category:
        parts.append(category)
    parts.append(prompt)
    full_prompt = ", ".join(parts)

    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
    with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
        out = pipe(
            full_prompt,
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
