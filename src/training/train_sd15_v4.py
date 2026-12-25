"""SD 1.5 enhanced LoRA training (v4 / option Y).

Pipeline:
  1. Load SD 1.5 base, optionally fuse a pixel-art SD 1.5 LoRA into the UNet.
  2. Add a fresh LoRA adapter (rank 64, attention + FFN) to UNet.
  3. Train on data/metadata_v3.jsonl with caption_short + category tokens,
     Min-SNR loss, 8-bit AdamW, cudnn.benchmark.
  4. Save full accelerator state + LoRA every save_interval; resume-safe.
  5. Optional wall-clock time limit for short sessions.
"""

from __future__ import annotations

import json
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

from src.training.face_mask import make_face_weight_mask
from src.training.preprocess import chroma_key_encode
from src.training.sd15_v4_config import SD15V4Config


# ---------- Dataset ----------


class _SD15V4Dataset(Dataset):
    """Reads v3 metadata; returns (RGB tensor in [-1,1], caption)."""

    def __init__(
        self,
        records: list[dict],
        raw_root: Path,
        resolution: int,
        trigger: str,
        use_category: bool,
        caption_dropout: float,
        seed: int,
        face_mode: bool = False,
    ):
        self.records = records
        self.raw_root = raw_root
        self.resolution = resolution
        self.trigger = trigger
        self.use_category = use_category
        self.caption_dropout = caption_dropout
        self.rng = random.Random(seed)
        self.face_mode = face_mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        from src.data.skin_io import load_skin

        r = self.records[idx]
        skin_path = self.raw_root / r["relpath"].replace("\\", "/")

        if self.face_mode:
            # Pre-extracted face PNG (e.g. 256x256). Skip the 64x64 load_skin check.
            img = Image.open(skin_path).convert("RGBA")
            rgb = chroma_key_encode(img)
            if rgb.size != (self.resolution, self.resolution):
                rgb = rgb.resize((self.resolution, self.resolution), Image.NEAREST)
        else:
            skin = load_skin(skin_path)
            rgb = chroma_key_encode(skin)
            rgb = rgb.resize((self.resolution, self.resolution), Image.NEAREST)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        if self.rng.random() < self.caption_dropout:
            caption = ""
        else:
            if self.face_mode:
                # Face dataset already has trigger + category prepended in caption_short
                caption = (r.get("caption_short") or self.trigger).strip()
            else:
                parts = [self.trigger]
                if self.use_category and r.get("category_v3"):
                    parts.append(str(r["category_v3"]))
                short = (r.get("caption_short") or "").strip()
                if short:
                    parts.append(short)
                caption = ", ".join(parts)

        return {"pixel_values": tensor, "caption": caption}


def _collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "captions": [b["caption"] for b in batch],
    }


# ---------- Min-SNR weighting ----------


def _compute_min_snr_weights(timesteps, alphas_cumprod, gamma: float) -> torch.Tensor:
    alpha = alphas_cumprod[timesteps]
    snr = alpha / (1.0 - alpha)
    weight = torch.minimum(snr, torch.full_like(snr, gamma)) / snr
    return weight


# ---------- Main ----------


def train(cfg: SD15V4Config, resume_from: Path | None = None) -> None:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
    )
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel, CLIPTokenizer

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = cfg.output_dir / "samples"
    samples_dir.mkdir(exist_ok=True)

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
        print(f"[train] pixel_art_lora={cfg.pixel_art_lora} fuse={cfg.fuse_pixel_art}")
        print(f"[train] lora_rank={cfg.lora_rank} 8bit_adam={cfg.use_8bit_adam} "
              f"min_snr={cfg.use_min_snr}(g={cfg.min_snr_gamma}) "
              f"cudnn_bench={cfg.enable_cudnn_benchmark}")

    # ---- Load components ----
    tokenizer = CLIPTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(cfg.base_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(cfg.base_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(cfg.base_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(cfg.base_model, subfolder="scheduler")

    # ---- Optionally fuse pixel-art LoRA ----
    if cfg.pixel_art_lora and cfg.fuse_pixel_art:
        if accelerator.is_main_process:
            print(f"[train] fusing pixel-art LoRA: {cfg.pixel_art_lora}")
        tmp_pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=noise_scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        load_kwargs: dict = {}
        if cfg.pixel_art_lora_weight:
            load_kwargs["weight_name"] = cfg.pixel_art_lora_weight
        try:
            tmp_pipe.load_lora_weights(cfg.pixel_art_lora, **load_kwargs)
            tmp_pipe.fuse_lora(lora_scale=cfg.pixel_art_scale)
            tmp_pipe.unload_lora_weights()
            if accelerator.is_main_process:
                print("[train] pixel-art LoRA fused into UNet")
        except Exception as e:
            if accelerator.is_main_process:
                print(f"[train] pixel-art LoRA fuse failed ({e}); continuing without it")
        del tmp_pipe

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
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
    text_encoder.to(device, dtype=weight_dtype)
    unet.to(device, dtype=torch.float32)

    # ---- LoRA on UNet ----
    lora_cfg = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        target_modules=list(cfg.lora_target_modules),
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    unet = get_peft_model(unet, lora_cfg)
    if accelerator.is_main_process:
        unet.print_trainable_parameters()

    trainable_params = [p for p in unet.parameters() if p.requires_grad]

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

    train_ds = _SD15V4Dataset(
        records=records,
        raw_root=raw_root,
        resolution=cfg.resolution,
        trigger=cfg.trigger,
        use_category=cfg.use_category_token,
        caption_dropout=cfg.caption_dropout,
        seed=cfg.seed,
        face_mode=cfg.face_mode,
    )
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

    # ---- Optimizer ----
    optimizer_cls = torch.optim.AdamW
    if cfg.use_8bit_adam:
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
            if accelerator.is_main_process:
                print("[train] using bitsandbytes AdamW8bit")
        except Exception as e:
            if accelerator.is_main_process:
                print(f"[train] bitsandbytes unavailable ({e}); using torch AdamW")

    optimizer = optimizer_cls(trainable_params, lr=cfg.learning_rate, weight_decay=1e-2)
    lr_scheduler = get_scheduler(
        cfg.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.lr_warmup_steps,
        num_training_steps=cfg.train_steps,
    )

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

    # Pre-compute the face-weight mask if requested. Latent size = resolution/8.
    face_mask: torch.Tensor | None = None
    if cfg.face_loss_weight and cfg.face_loss_weight != 1.0:
        latent_size = cfg.resolution // 8
        face_mask = make_face_weight_mask(
            latent_h=latent_size,
            latent_w=latent_size,
            head_strip_h=latent_size // 4,  # top quarter = head + hat strip
            weight=cfg.face_loss_weight,
            device=device,
            dtype=torch.float32,
        )
        if accelerator.is_main_process:
            print(f"[train] face_loss_weight={cfg.face_loss_weight} "
                  f"(top {latent_size // 4}/{latent_size} latent rows)")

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

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                # Apply face-region spatial weighting before reducing spatial dims.
                if face_mask is not None:
                    loss = loss * face_mask  # broadcasts (B, C, H, W) * (1, 1, H, W)
                loss = loss.mean(dim=list(range(1, loss.ndim)))

                if cfg.use_min_snr:
                    weights = _compute_min_snr_weights(timesteps, alphas_cumprod, cfg.min_snr_gamma)
                    loss = loss * weights

                loss = loss.mean()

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
                    _save_checkpoint(accelerator, unet, cfg, global_step)

                if global_step >= cfg.train_steps:
                    break

                if cfg.time_limit_seconds and (time.time() - t_start) > cfg.time_limit_seconds:
                    if accelerator.is_main_process:
                        print(f"[train] time limit ({cfg.time_limit_seconds:.0f}s) reached at "
                              f"step {global_step}; saving and stopping.")
                    _save_checkpoint(accelerator, unet, cfg, global_step)
                    pbar.close()
                    return

    pbar.close()
    if accelerator.is_main_process:
        _save_lora(accelerator, unet, cfg.output_dir / "final")
        print(f"[train] done. saved to {cfg.output_dir / 'final'}")


# ---------- Checkpointing ----------


def _save_lora(accelerator, unet, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(unet)
    unwrapped.save_pretrained(str(out_dir))
    print(f"[ckpt] saved LoRA to {out_dir}")


def _save_checkpoint(accelerator, unet, cfg: SD15V4Config, global_step: int) -> None:
    step_dir = cfg.output_dir / f"step_{global_step}"
    state_dir = step_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    accelerator.save_state(str(state_dir))
    (state_dir / "step.txt").write_text(str(global_step))

    if accelerator.is_main_process:
        _save_lora(accelerator, unet, step_dir / "lora")
        _prune_old_checkpoints(cfg)


def _prune_old_checkpoints(cfg: SD15V4Config) -> None:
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
