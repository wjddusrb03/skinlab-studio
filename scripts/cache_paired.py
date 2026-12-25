"""Cache SDXL text, IP-Adapter Plus reference tokens and matching VAE latents offline."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

from src.training.preprocess import upscale_for_training


@torch.no_grad()
def cache(folder, out, resolution=768):
    from transformers import (
        CLIPImageProcessor,
        CLIPVisionModelWithProjection,
        CLIPTextModel,
        CLIPTextModelWithProjection,
        CLIPTokenizer,
    )
    from diffusers import AutoencoderKL

    if out.exists() or resolution not in (512, 768):
        raise ValueError("Use a new output file and a supported resolution")
    raw = (folder / "pairs.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if (
        not rows
        or len({r["group"] for r in rows}) != len(rows)
        or any(r["split"] not in ("train", "valid") for r in rows)
    ):
        raise ValueError("Bad pair groups")
    names = [r["key"] for r in rows]
    if any(not name.replace("_", "").isalnum() for name in names):
        raise ValueError("Invalid key")
    prompts = [r["prompt"] for r in rows]
    dtype = torch.bfloat16
    kwargs = dict(torch_dtype=dtype, local_files_only=True, use_safetensors=True)
    base = "stabilityai/stable-diffusion-xl-base-1.0"
    features = []
    for cls, suffix in [(CLIPTextModel, ""), (CLIPTextModelWithProjection, "_2")]:
        tokenizer = CLIPTokenizer.from_pretrained(
            base, subfolder="tokenizer" + suffix, local_files_only=True
        )
        encoder = (
            cls.from_pretrained(base, subfolder="text_encoder" + suffix, **kwargs).to("cuda").eval()
        )
        hidden, pooled = [], []
        for i in range(0, len(rows), 16):
            ids = tokenizer(
                prompts[i : i + 16],
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).input_ids
            result = encoder(ids.cuda(), output_hidden_states=True)
            hidden.append(result.hidden_states[-2].cpu())
            if suffix:
                pooled.append(result.text_embeds.cpu())
            del result
        features.append(torch.cat(hidden))
        del encoder
    print("text", len(rows), flush=True)
    pre = CLIPImageProcessor()
    vision = (
        CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter", subfolder="models/image_encoder", **kwargs
        )
        .to("cuda")
        .eval()
    )
    tokens = []
    for i in range(0, len(rows), 8):
        batch = [
            Image.open(folder / "reference" / (name + ".png")).convert("RGB")
            for name in names[i : i + 8]
        ]
        pixels = pre(images=batch, return_tensors="pt").pixel_values.to("cuda", dtype)
        tokens.append(vision(pixels, output_hidden_states=True).hidden_states[-2][:, None].cpu())
    del vision
    torch.cuda.empty_cache()
    print("ip", tokens[0].shape, flush=True)
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", **kwargs).to("cuda").eval()
    vae.enable_slicing()
    codes = []
    for i, name in enumerate(names):
        with Image.open(folder / "skin" / (name + ".png")) as im:
            atlas = upscale_for_training(im, resolution)
        rgb = torch.from_numpy(np.array(atlas)).permute(2, 0, 1)[None].to("cuda", dtype) / 127.5 - 1
        latent = vae.encode(rgb).latent_dist.mode() * vae.config.scaling_factor
        codes.append(latent.cpu())
        if i % 64 == 0:
            print("vae", i, flush=True)
    data = dict(
        text=torch.cat(features, dim=-1),
        pooled=torch.cat(pooled),
        image=torch.cat(tokens),
        latents=torch.cat(codes),
        train=torch.tensor([r["split"] == "train" for r in rows]),
    )
    if not all(torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite features")
    save_file(
        data,
        str(out),
        metadata={"sha256": hashlib.sha256(raw).hexdigest(), "resolution": str(resolution)},
    )
    print("cached", {k: list(v.shape) for k, v in data.items()})


if __name__ == "__main__":
    import importlib.util
    import sys

    spec = importlib.util.find_spec("xformers")
    if spec is not None and spec.origin is None:
        sys.modules["xformers"] = None
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    cache(a.pairs, a.out)
