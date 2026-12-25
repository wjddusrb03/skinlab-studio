"""SDXL LoRA training for Minecraft skin generation (v3).

Workflow:
  1. Load SDXL base + (optionally) fuse a pixel-art LoRA into the base UNet so
     training happens on top of an already pixel-art-aware backbone.
  2. Add a fresh LoRA adapter to UNet and to BOTH text encoders.
  3. Train on the v3 filtered dataset (15K skins) with caption_short and an
     optional category-token prefix.
  4. Checkpoint full accelerator state every save_interval — interruption-safe.

Designed for a single 16GB GPU (RTX 5070 Ti / Blackwell). To stay under VRAM:
  - batch=1, gradient accumulation up to 4 (effective batch 4)
  - bf16, gradient checkpointing
  - SDXL VAE replaced with fp16-fix VAE
  - 768x768 default resolution
"""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.training.preprocess import CHROMA_KEY, chroma_key_encode
from src.training.sdxl_config import SDXLTrainConfig


# ---------- Dataset ----------


class _SDXLSkinDataset(Dataset):
    """Reads the v3 metadata, returns (RGB tensor in [-1,1], caption)."""

    def __init__(
        self,
        records: list[dict],
        raw_root: Path,
        resolution: int,
        trigger: str,
        use_category: bool,
        caption_dropout: float,
        seed: int,
        caption_mode: str = "short",
        short_caption_prob: float = 0.7,
        long_caption_max_chars: int = 250,
    ):
        self.records = records
        self.raw_root = raw_root
        self.resolution = resolution
        self.trigger = trigger
        self.use_category = use_category
        self.caption_dropout = caption_dropout
        self.rng = random.Random(seed)
        self.caption_mode = caption_mode
        self.short_caption_prob = short_caption_prob
        self.long_caption_max_chars = long_caption_max_chars

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        r = self.records[idx]
        from src.data.skin_io import load_skin

        skin_path = self.raw_root / r["relpath"].replace("\\", "/")
        skin = load_skin(skin_path)
        rgb = chroma_key_encode(skin)
        rgb = rgb.resize((self.resolution, self.resolution), Image.NEAREST)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        # CFG-style caption dropout: occasionally use empty prompt
        if self.rng.random() < self.caption_dropout:
            caption = ""
        else:
            # Decide which caption form to use this iteration
            use_short = (
                self.caption_mode == "short"
                or (self.caption_mode == "random" and self.rng.random() < self.short_caption_prob)
            )
            short_text = (r.get("caption_short") or "").strip()
            long_text = (r.get("caption_auto") or "").strip()

            # Honor mode but degrade gracefully if the chosen field is empty
            if use_short and not short_text and long_text:
                use_short = False
            if not use_short and not long_text and short_text:
                use_short = True

            parts = [self.trigger]
            if self.use_category:
                # Prefer primary_category (v13+); fall back to category_v3 (legacy)
                cat_token = r.get("primary_category") or r.get("category_v3")
                if cat_token and cat_token != "uncategorized":
                    parts.append(str(cat_token))

            if use_short and short_text:
                parts.append(short_text)
            elif long_text:
                # Truncate long caption to roughly fit CLIP token budget
                if len(long_text) > self.long_caption_max_chars:
                    long_text = long_text[: self.long_caption_max_chars].rsplit(" ", 1)[0] + "..."
                parts.append(long_text)

            caption = ", ".join(parts)

        return {"pixel_values": tensor, "caption": caption}


def _collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "captions": [b["caption"] for b in batch],
    }


# ---------- Encoding helpers ----------


def _tokenize(tokenizer, captions: list[str], device) -> torch.Tensor:
    tokens = tokenizer(
        captions,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return tokens.input_ids.to(device)


def _encode_prompts(
    captions: list[str],
    tokenizer_one,
    tokenizer_two,
    text_encoder_one,
    text_encoder_two,
    device,
):
    """Returns (prompt_embeds, pooled_prompt_embeds) suitable for SDXL UNet."""
    ids_one = _tokenize(tokenizer_one, captions, device)
    ids_two = _tokenize(tokenizer_two, captions, device)

    out_one = text_encoder_one(ids_one, output_hidden_states=True)
    embeds_one = out_one.hidden_states[-2]

    out_two = text_encoder_two(ids_two, output_hidden_states=True)
    embeds_two = out_two.hidden_states[-2]
    pooled = out_two[0]

    prompt_embeds = torch.cat([embeds_one, embeds_two], dim=-1)
    return prompt_embeds, pooled


def _compute_time_ids(batch_size: int, resolution: int, device, dtype) -> torch.Tensor:
    """SDXL micro-conditioning time ids: (orig_h, orig_w, crop_h, crop_w, target_h, target_w)."""
    add_time_ids = torch.tensor(
        [resolution, resolution, 0, 0, resolution, resolution],
        device=device,
        dtype=dtype,
    )
    return add_time_ids.unsqueeze(0).expand(batch_size, -1)


def _compute_min_snr_weights(timesteps, alphas_cumprod, gamma: float) -> torch.Tensor:
    alpha = alphas_cumprod[timesteps]
    snr = alpha / (1.0 - alpha)
    weight = torch.minimum(snr, torch.full_like(snr, gamma)) / snr
    return weight


# ---------- Main ----------


def train(cfg: SDXLTrainConfig, resume_from: Path | None = None) -> None:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoTokenizer,
        CLIPTextModel,
        CLIPTextModelWithProjection,
    )

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = cfg.output_dir / "samples"
    samples_dir.mkdir(exist_ok=True)
    state_dir = cfg.output_dir / "state"

    cfg_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
    with open(cfg.output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2, default=str)

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
    )
    set_seed(cfg.seed)
    device = accelerator.device

    if cfg.enable_cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    if accelerator.is_main_process:
        print(f"[train] device={device} mixed_precision={cfg.mixed_precision}")
        print(f"[train] base model: {cfg.base_model}")
        print(f"[train] grad_ckpt={cfg.gradient_checkpointing} "
              f"xformers={cfg.enable_xformers} 8bit_adam={cfg.use_8bit_adam} "
              f"cudnn_bench={cfg.enable_cudnn_benchmark}")

    # ---- Load tokenizers / encoders / vae / unet ----
    tokenizer_one = AutoTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer")
    tokenizer_two = AutoTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer_2")
    text_encoder_one = CLIPTextModel.from_pretrained(cfg.base_model, subfolder="text_encoder")
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        cfg.base_model, subfolder="text_encoder_2"
    )

    if cfg.vae_override:
        vae = AutoencoderKL.from_pretrained(cfg.vae_override)
    else:
        vae = AutoencoderKL.from_pretrained(cfg.base_model, subfolder="vae")

    unet = UNet2DConditionModel.from_pretrained(cfg.base_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(cfg.base_model, subfolder="scheduler")

    # ---- Optionally fuse pixel-art LoRA into UNet ----
    if cfg.pixel_art_lora and cfg.fuse_pixel_art:
        if accelerator.is_main_process:
            print(f"[train] fusing pixel-art LoRA: {cfg.pixel_art_lora}")
        # Build a temporary pipeline just to use its load_lora_weights API.
        tmp_pipe = StableDiffusionXLPipeline(
            vae=vae,
            text_encoder=text_encoder_one,
            text_encoder_2=text_encoder_two,
            tokenizer=tokenizer_one,
            tokenizer_2=tokenizer_two,
            unet=unet,
            scheduler=noise_scheduler,
        )
        load_kwargs = {}
        if cfg.pixel_art_lora_weight:
            load_kwargs["weight_name"] = cfg.pixel_art_lora_weight
        tmp_pipe.load_lora_weights(cfg.pixel_art_lora, **load_kwargs)
        tmp_pipe.fuse_lora(lora_scale=1.0)
        tmp_pipe.unload_lora_weights()
        del tmp_pipe

    # Freeze everything; LoRA params will be added below
    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    unet.requires_grad_(False)

    weight_dtype = (
        torch.bfloat16 if cfg.mixed_precision == "bf16"
        else torch.float16 if cfg.mixed_precision == "fp16"
        else torch.float32
    )
    vae_dtype = (
        torch.bfloat16 if cfg.vae_dtype == "bf16"
        else torch.float16 if cfg.vae_dtype == "fp16"
        else torch.float32
    )
    vae.to(device, dtype=vae_dtype)
    text_encoder_one.to(device, dtype=weight_dtype)
    text_encoder_two.to(device, dtype=weight_dtype)
    unet.to(device, dtype=torch.float32)

    if cfg.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
        if cfg.train_text_encoder:
            text_encoder_one.gradient_checkpointing_enable()
            text_encoder_two.gradient_checkpointing_enable()

    if cfg.enable_xformers:
        try:
            unet.enable_xformers_memory_efficient_attention()
        except Exception as e:
            print(f"[train] xformers unavailable: {e}; falling back to SDPA")

    # ---- Add LoRA adapters ----
    unet_lora_cfg = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        target_modules=list(cfg.lora_target_modules),
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    if cfg.init_lora_from is not None:
        # Warm-start path: load PEFT adapter directly from an existing checkpoint.
        # This uses pa_v2's adapter_config.json (rank/targets), so cfg.lora_*
        # are ignored. They must match the checkpoint's config for this to work.
        from peft import PeftModel
        init_path = Path(cfg.init_lora_from)
        if not (init_path / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"init_lora_from: missing adapter_model.safetensors in {init_path}")
        unet = PeftModel.from_pretrained(unet, str(init_path), is_trainable=True)
        if accelerator.is_main_process:
            print(f"[train] warm-start: loaded LoRA from {init_path}")
            print(f"        (pa_v2 init_lora_weights, rank/targets from adapter_config.json)")
    else:
        unet = get_peft_model(unet, unet_lora_cfg)

    text_encoder_lora_cfg = LoraConfig(
        r=cfg.text_encoder_lora_rank,
        lora_alpha=cfg.text_encoder_lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    if cfg.train_text_encoder:
        text_encoder_one = get_peft_model(text_encoder_one, text_encoder_lora_cfg)
        text_encoder_two = get_peft_model(text_encoder_two, text_encoder_lora_cfg)

    if accelerator.is_main_process:
        unet.print_trainable_parameters()
        if cfg.train_text_encoder:
            text_encoder_one.print_trainable_parameters()
            text_encoder_two.print_trainable_parameters()

    trainable = [{"params": [p for p in unet.parameters() if p.requires_grad], "lr": cfg.learning_rate}]
    if cfg.train_text_encoder:
        trainable.append({
            "params": [p for p in text_encoder_one.parameters() if p.requires_grad],
            "lr": cfg.text_encoder_lr,
        })
        trainable.append({
            "params": [p for p in text_encoder_two.parameters() if p.requires_grad],
            "lr": cfg.text_encoder_lr,
        })

    # ---- Dataset ----
    metadata_path = cfg.project_root / cfg.metadata_path
    raw_root = cfg.project_root / "data" / "raw"
    records: list[dict] = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if accelerator.is_main_process:
        print(f"[train] dataset records: {len(records):,}")

    train_ds = _SDXLSkinDataset(
        records=records,
        raw_root=raw_root,
        resolution=cfg.resolution,
        trigger=cfg.trigger,
        use_category=cfg.use_category_token,
        caption_dropout=cfg.caption_dropout,
        seed=cfg.seed,
        caption_mode=cfg.caption_mode,
        short_caption_prob=cfg.short_caption_prob,
        long_caption_max_chars=cfg.long_caption_max_chars,
    )
    if accelerator.is_main_process:
        print(f"[train] caption_mode={cfg.caption_mode} "
              f"short_prob={cfg.short_caption_prob}")
    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=cfg.dataloader_workers,
        pin_memory=True,
        persistent_workers=cfg.dataloader_workers > 0,
        drop_last=True,
    )

    # ---- Optimizer / scheduler ----
    optimizer_cls = torch.optim.AdamW
    if cfg.use_8bit_adam:
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
            if accelerator.is_main_process:
                print("[train] using bitsandbytes AdamW8bit")
        except Exception as e:
            if accelerator.is_main_process:
                print(f"[train] bitsandbytes unavailable ({e}); falling back to torch AdamW")
    optimizer = optimizer_cls(trainable, lr=cfg.learning_rate, weight_decay=1e-2)
    scheduler_kwargs: dict = {}
    if cfg.lr_scheduler == "cosine_with_restarts":
        scheduler_kwargs["num_cycles"] = cfg.lr_num_cycles
    lr_scheduler = get_scheduler(
        cfg.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.lr_warmup_steps,
        num_training_steps=cfg.train_steps,
        **scheduler_kwargs,
    )
    if accelerator.is_main_process:
        print(f"[train] lr_scheduler={cfg.lr_scheduler} "
              f"warmup={cfg.lr_warmup_steps} "
              + (f"num_cycles={cfg.lr_num_cycles}" if cfg.lr_scheduler == "cosine_with_restarts" else ""))

    if cfg.train_text_encoder:
        unet, text_encoder_one, text_encoder_two, optimizer, loader, lr_scheduler = accelerator.prepare(
            unet, text_encoder_one, text_encoder_two, optimizer, loader, lr_scheduler
        )
    else:
        unet, optimizer, loader, lr_scheduler = accelerator.prepare(
            unet, optimizer, loader, lr_scheduler
        )

    # ---- Resume ----
    global_step = 0
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_absolute():
            resume_path = cfg.output_dir / resume_path
        if accelerator.is_main_process:
            print(f"[train] resuming from {resume_path}")
        accelerator.load_state(str(resume_path))
        step_marker = resume_path / "step.txt"
        if step_marker.exists():
            global_step = int(step_marker.read_text().strip())
        if accelerator.is_main_process:
            print(f"[train] resumed at global_step={global_step}")

    # ---- Train loop ----
    pbar = tqdm(
        total=cfg.train_steps,
        initial=global_step,
        desc="train",
        smoothing=0.05,
        disable=not accelerator.is_main_process,
    )
    losses_window: list[float] = []
    t_start = time.time()

    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)

    epoch = 0
    while global_step < cfg.train_steps:
        epoch += 1
        for batch in loader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(device, dtype=torch.float32)

                with torch.no_grad():
                    latents = vae.encode(pixel_values.to(vae_dtype)).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    latents = latents.to(weight_dtype)

                noise = torch.randn_like(latents)
                bs = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bs,), device=device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                if cfg.train_text_encoder:
                    prompt_embeds, pooled = _encode_prompts(
                        batch["captions"],
                        tokenizer_one, tokenizer_two,
                        text_encoder_one, text_encoder_two,
                        device,
                    )
                else:
                    with torch.no_grad():
                        prompt_embeds, pooled = _encode_prompts(
                            batch["captions"],
                            tokenizer_one, tokenizer_two,
                            text_encoder_one, text_encoder_two,
                            device,
                        )

                add_time_ids = _compute_time_ids(bs, cfg.resolution, device, weight_dtype)
                added_cond_kwargs = {"text_embeds": pooled, "time_ids": add_time_ids}

                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                ).sample

                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                loss = loss.mean(dim=list(range(1, loss.ndim)))

                if cfg.use_min_snr:
                    weights = _compute_min_snr_weights(timesteps, alphas_cumprod, cfg.min_snr_gamma)
                    loss = loss * weights

                loss = loss.mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_for_clip = [p for p in unet.parameters() if p.requires_grad]
                    if cfg.train_text_encoder:
                        params_for_clip += [p for p in text_encoder_one.parameters() if p.requires_grad]
                        params_for_clip += [p for p in text_encoder_two.parameters() if p.requires_grad]
                    accelerator.clip_grad_norm_(params_for_clip, cfg.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                pbar.update(1)
                losses_window.append(loss.item())
                if global_step % cfg.log_interval == 0 and accelerator.is_main_process:
                    avg = sum(losses_window) / len(losses_window)
                    losses_window.clear()
                    elapsed = time.time() - t_start
                    pbar.set_postfix({
                        "loss": f"{avg:.4f}",
                        "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
                        "ep": epoch,
                        "s/it": f"{elapsed / max(global_step, 1):.2f}",
                    })

                if cfg.save_interval and global_step % cfg.save_interval == 0:
                    _save_checkpoint(
                        accelerator, unet, text_encoder_one, text_encoder_two,
                        cfg, global_step,
                    )

                if global_step >= cfg.train_steps:
                    break

                # Wall-clock time limit — graceful stop with checkpoint
                if cfg.time_limit_seconds and (time.time() - t_start) > cfg.time_limit_seconds:
                    if accelerator.is_main_process:
                        print(f"[train] time limit ({cfg.time_limit_seconds:.0f}s) reached at "
                              f"step {global_step}; saving and stopping.")
                    _save_checkpoint(
                        accelerator, unet, text_encoder_one, text_encoder_two,
                        cfg, global_step,
                    )
                    pbar.close()
                    return

    pbar.close()
    if accelerator.is_main_process:
        _save_lora(accelerator, unet, text_encoder_one, text_encoder_two, cfg, cfg.output_dir / "final")
        print(f"[train] done. saved to {cfg.output_dir / 'final'}")


# ---------- Checkpointing ----------


def _save_lora(accelerator, unet, text_encoder_one, text_encoder_two, cfg, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped_unet = accelerator.unwrap_model(unet)
    (out_dir / "unet").mkdir(exist_ok=True)
    unwrapped_unet.save_pretrained(str(out_dir / "unet"))
    if cfg.train_text_encoder:
        accelerator.unwrap_model(text_encoder_one).save_pretrained(str(out_dir / "text_encoder"))
        accelerator.unwrap_model(text_encoder_two).save_pretrained(str(out_dir / "text_encoder_2"))
    print(f"[ckpt] saved LoRA to {out_dir}")


def _save_checkpoint(
    accelerator,
    unet,
    text_encoder_one,
    text_encoder_two,
    cfg: SDXLTrainConfig,
    global_step: int,
) -> None:
    """Full state checkpoint for resume + LoRA-only checkpoint for inference."""
    step_dir = cfg.output_dir / f"step_{global_step}"
    state_dir = step_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    accelerator.save_state(str(state_dir))
    (state_dir / "step.txt").write_text(str(global_step))

    if accelerator.is_main_process:
        _save_lora(
            accelerator, unet, text_encoder_one, text_encoder_two,
            cfg, step_dir / "lora",
        )
        _prune_old_checkpoints(cfg)


def _prune_old_checkpoints(cfg: SDXLTrainConfig) -> None:
    if cfg.keep_last_n_checkpoints <= 0:
        return
    step_dirs = sorted(
        (d for d in cfg.output_dir.iterdir() if d.is_dir() and d.name.startswith("step_")),
        key=lambda d: int(d.name.split("_")[1]),
    )
    excess = len(step_dirs) - cfg.keep_last_n_checkpoints
    if excess <= 0:
        return
    for d in step_dirs[:excess]:
        shutil.rmtree(d, ignore_errors=True)
        print(f"[ckpt] pruned {d}")


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    step_dirs = [
        d for d in output_dir.iterdir()
        if d.is_dir() and d.name.startswith("step_") and (d / "state").exists()
    ]
    if not step_dirs:
        return None
    step_dirs.sort(key=lambda d: int(d.name.split("_")[1]))
    return step_dirs[-1] / "state"
