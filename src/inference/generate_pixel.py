"""Pixel-diffusion inference (no VAE).

Loads a trained UNet 2D + frozen CLIP-L text encoder. Samples 64x64 RGB
chroma-key images via DDIM, then decodes to RGBA + applies UV mask.

Same downstream interface as `generate_skin_sd15_v4`: returns a 64x64 RGBA
PIL.Image suitable for our metrics, quantization, and renderer code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.training.preprocess import (
    TRIGGER_PROMPT,
    apply_uv_mask,
    chroma_key_decode,
)


def load_pixel_pipeline(
    unet_dir: str | Path,
    clip_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    from diffusers import DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    unet = UNet2DConditionModel.from_pretrained(str(unet_dir))
    unet = unet.to(device, dtype=dtype)
    unet.eval()

    tokenizer = CLIPTokenizer.from_pretrained(clip_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(clip_model, subfolder="text_encoder")
    text_encoder = text_encoder.to(device, dtype=dtype)
    text_encoder.eval()

    scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )

    return {
        "unet": unet,
        "tokenizer": tokenizer,
        "text_encoder": text_encoder,
        "scheduler": scheduler,
        "device": device,
        "dtype": dtype,
    }


def _encode_prompt(pipe, prompt: str, negative_prompt: str | None) -> torch.Tensor:
    tokenizer = pipe["tokenizer"]
    text_encoder = pipe["text_encoder"]
    device = pipe["device"]

    tokens = tokenizer(
        [prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_emb = text_encoder(tokens.input_ids.to(device))[0]

    neg = negative_prompt or ""
    neg_tokens = tokenizer(
        [neg],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    neg_emb = text_encoder(neg_tokens.input_ids.to(device))[0]

    # CFG: concat negative + positive
    return torch.cat([neg_emb, text_emb], dim=0)


@torch.no_grad()
def generate_skin_pixel(
    pipe,
    prompt: str,
    *,
    seed: int = 0,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.0,
    add_trigger: bool = True,
    category: str | None = None,
    negative_prompt: str | None = "blurry, photo, smooth shading, anti-aliased",
) -> Image.Image:
    unet = pipe["unet"]
    scheduler = pipe["scheduler"]
    device = pipe["device"]
    dtype = pipe["dtype"]

    parts: list[str] = []
    if add_trigger:
        parts.append(TRIGGER_PROMPT)
    if category:
        parts.append(category)
    parts.append(prompt)
    full_prompt = ", ".join(parts)

    text_emb = _encode_prompt(pipe, full_prompt, negative_prompt)

    scheduler.set_timesteps(num_inference_steps, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (1, 3, 64, 64), generator=generator, device=device, dtype=dtype,
    )
    latents = latents * scheduler.init_noise_sigma

    for t in scheduler.timesteps:
        x_in = torch.cat([latents] * 2)
        x_in = scheduler.scale_model_input(x_in, t)
        pred = unet(x_in, t, encoder_hidden_states=text_emb).sample
        pred_uncond, pred_text = pred.chunk(2)
        pred = pred_uncond + guidance_scale * (pred_text - pred_uncond)
        latents = scheduler.step(pred, t, latents).prev_sample

    img = (latents.clamp(-1, 1) + 1.0) / 2.0
    img = (img.float().cpu().numpy()[0].transpose(1, 2, 0) * 255).round().astype(np.uint8)
    rgb_pil = Image.fromarray(img, mode="RGB")
    skin = chroma_key_decode(rgb_pil)
    skin = apply_uv_mask(skin)
    return skin
