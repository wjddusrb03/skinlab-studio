"""SD 1.5 LoRA fine-tuning loop for Minecraft skin generation.

Trains a LoRA adapter on the UNet only (text encoder frozen). Skins are
chroma-key encoded and upscaled to 512x512 with NEAREST so each pixel-art
cell becomes a clean 8x8 patch the model can learn.

Reference: https://huggingface.co/docs/diffusers/training/lora
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from src.training.config import TrainConfig
from src.training.dataset import SkinDataset
from src.training.preprocess import (
    CHROMA_KEY,
    TRAIN_RESOLUTION,
    chroma_key_encode,
    format_caption,
)


# ---------- Dataset wrapper for training ----------


class _TrainDataset(Dataset):
    """Wraps SkinDataset to produce (RGB tensor in [-1,1], caption string)."""

    def __init__(self, base: SkinDataset, resolution: int = TRAIN_RESOLUTION):
        self.base = base
        self.resolution = resolution

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base.records[idx]
        from src.data.skin_io import load_skin
        skin = load_skin(sample["_abspath"])
        rgb = chroma_key_encode(skin)
        rgb = rgb.resize((self.resolution, self.resolution), Image.NEAREST)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0  # [-1, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        caption = format_caption(sample.get("caption_auto") or "")
        return {"pixel_values": tensor, "caption": caption}


def _collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "captions": [b["caption"] for b in batch],
    }


# ---------- Main train function ----------


def train(cfg: TrainConfig) -> None:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel, CLIPTokenizer

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = cfg.output_dir / "samples"
    samples_dir.mkdir(exist_ok=True)

    # Save config snapshot
    cfg_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
    with open(cfg.output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2, default=str)

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
    )
    set_seed(cfg.seed)
    device = accelerator.device

    print(f"[train] device={device} mixed_precision={cfg.mixed_precision}")
    print(f"[train] loading base model: {cfg.base_model}")

    # ---- Load base components ----
    tokenizer = CLIPTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(cfg.base_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(cfg.base_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(cfg.base_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(cfg.base_model, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    weight_dtype = torch.bfloat16 if cfg.mixed_precision == "bf16" else (
        torch.float16 if cfg.mixed_precision == "fp16" else torch.float32
    )
    vae.to(device, dtype=weight_dtype)
    text_encoder.to(device, dtype=weight_dtype)
    # UNet stays float32 for trainable LoRA params; non-trainable in weight_dtype.

    # ---- Add LoRA to UNet ----
    lora_cfg = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        target_modules=list(cfg.lora_target_modules),
        lora_dropout=0.0,
        bias="none",
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.to(device)
    unet.print_trainable_parameters()

    trainable_params = [p for p in unet.parameters() if p.requires_grad]

    # ---- Dataset ----
    base_ds = SkinDataset(
        root=cfg.project_root,
        target_size=64,
        require_outer=cfg.require_outer,
        model_filter=cfg.model_filter,
    )
    print(f"[train] base dataset size: {len(base_ds)}")
    if cfg.holdout_size > 0:
        rng = random.Random(cfg.seed)
        all_idx = list(range(len(base_ds)))
        rng.shuffle(all_idx)
        train_idx = all_idx[cfg.holdout_size :]
        base_ds_subset = Subset(base_ds, train_idx)
        # Restore .records access via attribute proxy
        base_ds_subset.records = [base_ds.records[i] for i in train_idx]  # type: ignore[attr-defined]
        train_ds = _TrainDataset(base_ds_subset)  # type: ignore[arg-type]
    else:
        train_ds = _TrainDataset(base_ds)
    print(f"[train] training set size: {len(train_ds)}")

    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate)
    lr_scheduler = get_scheduler(
        cfg.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.lr_warmup_steps,
        num_training_steps=cfg.train_steps,
    )

    unet, optimizer, loader, lr_scheduler = accelerator.prepare(
        unet, optimizer, loader, lr_scheduler
    )

    # ---- Train loop ----
    global_step = 0
    pbar = tqdm(total=cfg.train_steps, desc="train", smoothing=0.05)
    losses_window: list[float] = []
    t_start = time.time()

    epoch = 0
    while global_step < cfg.train_steps:
        epoch += 1
        for batch in loader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)

                # Encode to latents via VAE
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                # Add noise per sample
                noise = torch.randn_like(latents)
                bs = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bs,), device=device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Encode prompts
                with torch.no_grad():
                    tokens = tokenizer(
                        batch["captions"],
                        padding="max_length",
                        max_length=tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    encoder_hidden_states = text_encoder(tokens.input_ids.to(device))[0]

                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                pbar.update(1)
                losses_window.append(loss.item())
                if global_step % cfg.log_interval == 0:
                    avg = sum(losses_window) / len(losses_window)
                    losses_window.clear()
                    elapsed = time.time() - t_start
                    pbar.set_postfix({
                        "loss": f"{avg:.4f}",
                        "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
                        "ep": epoch,
                        "s/it": f"{elapsed/global_step:.2f}",
                    })

                if cfg.sample_interval and global_step % cfg.sample_interval == 0:
                    _save_eval_samples(
                        cfg, accelerator, unet, vae, text_encoder, tokenizer,
                        noise_scheduler_class=type(noise_scheduler),
                        global_step=global_step, samples_dir=samples_dir,
                        weight_dtype=weight_dtype,
                    )

                if cfg.save_interval and global_step % cfg.save_interval == 0:
                    _save_lora(accelerator, unet, cfg.output_dir / f"step_{global_step}")

                if global_step >= cfg.train_steps:
                    break

    pbar.close()
    _save_lora(accelerator, unet, cfg.output_dir / "final")
    print(f"[train] done. saved to {cfg.output_dir / 'final'}")


def _save_lora(accelerator, unet, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(unet)
    unwrapped.save_pretrained(str(out_dir))
    print(f"[ckpt] saved LoRA to {out_dir}")


@torch.no_grad()
def _save_eval_samples(
    cfg: TrainConfig,
    accelerator,
    unet,
    vae,
    text_encoder,
    tokenizer,
    noise_scheduler_class,
    global_step: int,
    samples_dir: Path,
    weight_dtype: torch.dtype,
) -> None:
    """Generate a few sample images from cfg.eval_prompts and save a grid."""
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_unet.eval()

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg.base_model,
        unet=unwrapped_unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        safety_checker=None,
        requires_safety_checker=False,
        torch_dtype=weight_dtype,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    from src.data.skin_render import render_montage
    from src.training.preprocess import apply_uv_mask, downscale_from_inference

    images = []
    skins = []
    autocast_dtype = weight_dtype if weight_dtype != torch.float32 else torch.bfloat16
    with torch.autocast(device_type=accelerator.device.type, dtype=autocast_dtype):
        for prompt in cfg.eval_prompts:
            img = pipe(
                prompt,
                num_inference_steps=20,
                guidance_scale=7.0,
                height=cfg.resolution,
                width=cfg.resolution,
                generator=torch.Generator(device=accelerator.device).manual_seed(cfg.seed),
            ).images[0]
            images.append(img)
            # Post-process: 512x512 -> 64x64 RGBA -> 3D montage preview
            skin64 = apply_uv_mask(downscale_from_inference(img))
            skins.append(skin64)

    # Compose 2-row grid: raw 512 outputs on top, rendered skin previews below
    raw_w, raw_h = images[0].size
    raw_thumb_h = 256
    raw_thumb_w = int(raw_w * raw_thumb_h / raw_h)
    cols = len(images)

    previews = [render_montage(s, model="classic", scale=4, with_outer=True) for s in skins]
    prev_max_w = max(p.width for p in previews)
    prev_max_h = max(p.height for p in previews)

    cell_w = max(raw_thumb_w, prev_max_w) + 4
    grid_h = raw_thumb_h + prev_max_h + 8
    grid = Image.new("RGB", (cell_w * cols, grid_h), (200, 200, 200))
    for i, (raw, prev) in enumerate(zip(images, previews)):
        x = i * cell_w + (cell_w - raw_thumb_w) // 2
        grid.paste(raw.resize((raw_thumb_w, raw_thumb_h), Image.LANCZOS), (x, 0))
        x2 = i * cell_w + (cell_w - prev.width) // 2
        prev_rgb = Image.new("RGB", prev.size, (200, 200, 200))
        prev_rgb.paste(prev, (0, 0), prev)
        grid.paste(prev_rgb, (x2, raw_thumb_h + 8))
    grid.save(samples_dir / f"step_{global_step:06d}.png")

    unwrapped_unet.train()
    del pipe
