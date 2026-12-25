"""Inference: SD 1.5 + trained LoRA -> 64x64 Minecraft skin PNG.

Pipeline:
1. Load base SD 1.5 + LoRA adapter
2. Generate at training resolution (e.g., 512x512)
3. NEAREST downscale to 64x64
4. Chroma-key decode (magenta -> transparent)
5. Apply UV mask (force unused regions to transparent)
6. Save PNG
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from src.data.skin_io import save_skin
from src.training.preprocess import (
    TRAIN_RESOLUTION,
    TRIGGER_PROMPT,
    apply_uv_mask,
    downscale_from_inference,
)


def load_pipeline(
    base_model: str,
    lora_dir: str | Path | None,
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

    if lora_dir is not None:
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(lora_dir))

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_skin(
    pipe,
    prompt: str,
    *,
    seed: int = 0,
    num_inference_steps: int = 25,
    guidance_scale: float = 7.0,
    resolution: int = TRAIN_RESOLUTION,
    add_trigger: bool = True,
) -> Image.Image:
    """Run the pipeline once and return a 64x64 RGBA Minecraft skin."""
    full_prompt = f"{TRIGGER_PROMPT}, {prompt}" if add_trigger else prompt
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
    with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
        out = pipe(
            full_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=resolution,
            width=resolution,
            generator=generator,
        ).images[0]

    skin64 = downscale_from_inference(out)
    skin64 = apply_uv_mask(skin64)
    return skin64


def generate_and_save(
    pipe,
    prompt: str,
    out_path: Path,
    **kwargs,
) -> Path:
    skin = generate_skin(pipe, prompt, **kwargs)
    save_skin(skin, out_path)
    return out_path
