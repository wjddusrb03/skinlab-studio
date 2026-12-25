"""Cascaded face refinement: v9 base skin + face-LoRA detail pass on head front.

Pipeline:
  1. Generate full 64x64 skin with v9 LoRA (existing pipeline).
  2. Extract head front 8x8 region (with hat composited on top).
  3. NEAREST upscale 8x8 -> 256x256.
  4. Run img2img with face-LoRA pipeline on the upscaled head crop
     at low strength (preserves shape, refines pixel detail).
  5. NEAREST downsample 256x256 -> 8x8.
  6. Paste back into the original 64x64 skin's head front + hat regions.

Why: SD 1.5 VAE's 8x downsample squeezes the head's 8x8 face into a single
1x1 latent cell during normal training. By zooming in 32x and running a
second diffusion pass with a face-specialized LoRA, the head crop occupies a
full 32x32 latent grid -> 1024x more representational capacity for face
detail.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.skin_format import get_body_parts
from src.training.preprocess import chroma_key_decode, chroma_key_encode


def _build_face_pipe(
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    face_lora_dir: str | Path | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    from diffusers import (
        DPMSolverMultistepScheduler,
        StableDiffusionImg2ImgPipeline,
    )
    from peft import PeftModel

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        base_model,
        safety_checker=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    if face_lora_dir is not None:
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(face_lora_dir))

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def refine_face(
    skin64: Image.Image,
    face_pipe,
    *,
    face_prompt: str,
    face_trigger: str = "mcface_v10",
    seed: int = 0,
    strength: float = 0.4,
    num_inference_steps: int = 25,
    guidance_scale: float = 7.0,
    upscale_size: int = 256,
) -> Image.Image:
    """Refine the head front of a 64x64 skin via a face-LoRA img2img pass.

    Returns a new 64x64 RGBA skin with only the head front pixels updated.
    Hat outer layer is preserved as-is from the input (we composite over base
    when extracting, then bake into the head front and clear the hat region).
    """
    if skin64.mode != "RGBA":
        skin64 = skin64.convert("RGBA")

    parts = get_body_parts("classic")
    base_uv = parts["head"].faces()["front"]
    hat_uv = parts["hat"].faces()["front"]

    # Composite hat over base for what the player sees
    base_crop = skin64.crop(base_uv)
    hat_crop = skin64.crop(hat_uv)
    composite = Image.alpha_composite(base_crop, hat_crop)

    # Match training-time distribution: transparent pixels become magenta
    # (chroma-key) rather than white. Otherwise the face LoRA never saw
    # white-background inputs and produces noise.
    face_8 = chroma_key_encode(composite)

    # Upscale 8x8 -> 256x256 NEAREST
    face_up = face_8.resize((upscale_size, upscale_size), Image.NEAREST)

    # Build prompt
    parts_p = [face_trigger]
    if face_prompt:
        parts_p.append(face_prompt)
    full_prompt = ", ".join(parts_p)

    generator = torch.Generator(device=face_pipe.device).manual_seed(seed)
    autocast_dtype = face_pipe.dtype if face_pipe.dtype != torch.float32 else torch.bfloat16
    with torch.autocast(device_type=face_pipe.device.type, dtype=autocast_dtype):
        out = face_pipe(
            prompt=full_prompt,
            image=face_up,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

    # Downsample 256x256 -> 8x8 NEAREST, then chroma-key decode back to RGBA
    refined_8_rgb = out.resize((8, 8), Image.NEAREST)
    refined_8 = chroma_key_decode(refined_8_rgb)

    # Paste refined head back into the skin (base layer); clear the hat front
    # region since the refined output already has hat composited on top.
    new_skin = skin64.copy()
    new_skin.paste(refined_8, base_uv[:2], refined_8)
    arr = np.asarray(new_skin, dtype=np.uint8).copy()
    x0, y0, x1, y1 = hat_uv
    arr[y0:y1, x0:x1, 3] = 0
    return Image.fromarray(arr, mode="RGBA")
