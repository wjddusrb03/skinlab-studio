"""SDXL inference: base + pixel-art LoRA + our trained LoRA -> 64x64 skin PNG.

Mirrors `src/inference/generate.py` but uses StableDiffusionXLPipeline and
applies the LoRA stack the same way training did:
  1. Load SDXL base pipeline.
  2. Load pixel-art LoRA -> fuse into base -> unload (same as training).
  3. Attach our trained LoRA via PEFT (UNet + optional text encoders).
  4. Generate at native SDXL-friendly resolution, NEAREST downscale to 64x64,
     decode chroma key and apply UV mask.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from src.inference.finish import decode_atlas
from src.training.preprocess import (
    TRIGGER_PROMPT,
    apply_uv_mask,
    downscale_from_inference,
)


def load_sdxl_pipeline(
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    pixel_art_lora: str | None = "nerijs/pixel-art-xl",
    pixel_art_weight_name: str | None = "pixel-art-xl.safetensors",
    pixel_art_scale: float = 1.0,
    lora_dir: str | Path | None = None,
    vae_override: str | None = "madebyollin/sdxl-vae-fp16-fix",
    enable_ip_adapter: bool = False,
    ip_adapter_scale: float = 0.6,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    paired_path: str | Path | None = None,
):
    """Load SDXL + pixel-art LoRA + our LoRA, optionally with IP-Adapter.

    enable_ip_adapter: if True, attach h94/IP-Adapter-plus (SDXL). This requires
        passing `ip_adapter_image=<PIL>` at generation time. The PEFT LoRA wrapper
        breaks IP-Adapter image_embeds routing, so when enable_ip_adapter=True we
        merge our LoRA into the base UNet via merge_and_unload (irreversible for
        this pipe instance — fine for inference).
    """
    if paired_path is not None and (not enable_ip_adapter or lora_dir is None):
        raise ValueError("The paired adapter needs IP-Adapter Plus and pa_v4.")
    # A partial xformers uninstall can leave an empty namespace and dist-info
    # on Windows. Ignore it for this process and let PyTorch use native SDPA.
    import importlib.util
    import sys
    spec = importlib.util.find_spec("xformers")
    if spec is not None and spec.origin is None and "xformers" not in sys.modules:
        sys.modules["xformers"] = None

    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        StableDiffusionXLPipeline,
    )
    from peft import PeftModel

    kwargs = {"torch_dtype": dtype}
    if vae_override:
        kwargs["vae"] = AutoencoderKL.from_pretrained(vae_override, torch_dtype=dtype)

    pipe = StableDiffusionXLPipeline.from_pretrained(base_model, **kwargs)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    if pixel_art_lora is not None:
        load_kwargs: dict = {}
        if pixel_art_weight_name:
            load_kwargs["weight_name"] = pixel_art_weight_name
        pipe.load_lora_weights(pixel_art_lora, **load_kwargs)
        pipe.fuse_lora(lora_scale=pixel_art_scale)
        pipe.unload_lora_weights()

    if lora_dir is not None:
        lora_dir = Path(lora_dir)
        unet_dir = lora_dir / "unet"
        if not unet_dir.exists():
            # Allow passing the unet/ subdir directly
            unet_dir = lora_dir

        if enable_ip_adapter:
            # IP-Adapter doesn't play nice with PeftModel wrapper — merge LoRA into
            # base UNet so it stays a regular UNet2DConditionModel.
            peft_unet = PeftModel.from_pretrained(pipe.unet, str(unet_dir))
            pipe.unet = peft_unet.merge_and_unload()
        else:
            pipe.unet = PeftModel.from_pretrained(pipe.unet, str(unet_dir))

        te_dir = lora_dir / "text_encoder"
        te2_dir = lora_dir / "text_encoder_2"
        if te_dir.exists():
            pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, str(te_dir))
        if te2_dir.exists():
            pipe.text_encoder_2 = PeftModel.from_pretrained(pipe.text_encoder_2, str(te2_dir))

    if enable_ip_adapter:
        # Plus variant needs CLIP ViT-H/14 image encoder (not the default).
        from transformers import CLIPVisionModelWithProjection
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=dtype,
        )
        pipe.image_encoder = image_encoder
        pipe.load_ip_adapter(
            "h94/IP-Adapter", subfolder="sdxl_models",
            weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
        )
        pipe.set_ip_adapter_scale(ip_adapter_scale)

    pipe = pipe.to(device)
    if paired_path is not None:
        from src.models.paired_lora import fingerprint, merge_adapter
        merge_adapter(pipe.unet, paired_path, fingerprint(unet_dir.parent))
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_skin_sdxl(
    pipe,
    prompt: str,
    *,
    seed: int = 0,
    num_inference_steps: int = 28,
    guidance_scale: float = 7.0,
    resolution: int = 768,
    add_trigger: bool = True,
    category: str | None = None,
    negative_prompt: str | None = "blurry, photo, realistic, smooth shading, anti-aliased",
    reference_image: Image.Image | None = None,
    sampling: str = "nearest",
    raw_path: Path | None = None,
) -> Image.Image:
    """Run SDXL pipeline once and return a 64x64 RGBA Minecraft skin.

    reference_image: optional PIL image for IP-Adapter conditioning. Requires
        pipe loaded with enable_ip_adapter=True. Style/color of the reference
        will influence the output (strength controlled by ip_adapter_scale set
        when the pipe was built).
    """
    parts: list[str] = []
    if add_trigger:
        parts.append(TRIGGER_PROMPT)
    if category:
        parts.append(category)
    parts.append(prompt)
    full_prompt = ", ".join(parts)

    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
    pipe_kwargs = dict(
        prompt=full_prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        height=resolution,
        width=resolution,
        generator=generator,
    )
    if reference_image is not None:
        pipe_kwargs["ip_adapter_image"] = reference_image
    with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
        out = pipe(**pipe_kwargs).images[0]

    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(raw_path)
    return decode_atlas(out, sampling=sampling)


def refine_skin_img2img(
    pipe,
    prompt: str,
    init_image: Image.Image,
    *,
    seed: int = 0,
    strength: float = 0.3,
    num_inference_steps: int = 28,
    guidance_scale: float = 7.0,
    resolution: int = 768,
    add_trigger: bool = True,
    category: str | None = None,
    negative_prompt: str | None = "blurry, photo, realistic, smooth shading, anti-aliased",
) -> Image.Image:
    """Img2img refinement pass on an existing 768x768 generation.

    Builds (or reuses cached) an Img2Img pipeline sharing components with
    `pipe`, then runs a low-denoise re-pass for detail enhancement. Returns
    a 64x64 RGBA skin (downscale + UV-mask applied).
    """
    from diffusers import AutoPipelineForImage2Image

    # Cache the img2img pipeline on the text2img pipe object to avoid re-loading.
    img2img = getattr(pipe, "_cached_img2img", None)
    if img2img is None:
        img2img = AutoPipelineForImage2Image.from_pipe(pipe)
        img2img.set_progress_bar_config(disable=True)
        pipe._cached_img2img = img2img  # share weights, save VRAM

    parts: list[str] = []
    if add_trigger:
        parts.append(TRIGGER_PROMPT)
    if category:
        parts.append(category)
    parts.append(prompt)
    full_prompt = ", ".join(parts)

    # Ensure init_image is at refinement resolution
    if init_image.size != (resolution, resolution):
        init_image = init_image.resize((resolution, resolution), Image.NEAREST)

    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    autocast_dtype = pipe.dtype if pipe.dtype != torch.float32 else torch.bfloat16
    with torch.autocast(device_type=pipe.device.type, dtype=autocast_dtype):
        out = img2img(
            prompt=full_prompt,
            image=init_image,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=generator,
        ).images[0]

    skin64 = downscale_from_inference(out)
    skin64 = apply_uv_mask(skin64)
    return skin64
