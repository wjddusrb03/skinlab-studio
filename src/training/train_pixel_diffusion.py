"""Pixel diffusion training (v11+). VAE-free, 64x64 native UNet.

Same data path + chroma-key encoding as LoRA experiments, but instead of
encoding to a 4-channel 8x8 latent we keep the full 64x64 RGB and feed the
UNet directly. The UNet is small (~30-50M params depending on channel
config) so 64x64 fits comfortably in 16GB VRAM at batch 32+.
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

from src.training.pixel_diffusion_config import PixelDiffusionConfig
from src.training.preprocess import chroma_key_encode


def _hue_shift_rgba(skin_rgba: Image.Image, degrees: float) -> Image.Image:
    """Hue-rotate the OPAQUE region of an RGBA image, preserving alpha."""
    if skin_rgba.mode != "RGBA":
        skin_rgba = skin_rgba.convert("RGBA")
    arr = np.asarray(skin_rgba, dtype=np.uint8).copy()
    rgb = arr[..., :3]
    alpha = arr[..., 3]
    opaque = alpha >= 128
    if not opaque.any():
        return skin_rgba

    rgb_f = rgb[opaque].astype(np.float32) / 255.0
    # RGB -> HSV (lightweight)
    r, g, b = rgb_f[:, 0], rgb_f[:, 1], rgb_f[:, 2]
    mx = np.max(rgb_f, axis=1)
    mn = np.min(rgb_f, axis=1)
    df = mx - mn + 1e-8
    h = np.zeros_like(mx)
    mask_r = (mx == r) & (df > 1e-6)
    mask_g = (mx == g) & (df > 1e-6)
    mask_b = (mx == b) & (df > 1e-6)
    h[mask_r] = ((g - b) / df)[mask_r] % 6.0
    h[mask_g] = ((b - r) / df + 2.0)[mask_g]
    h[mask_b] = ((r - g) / df + 4.0)[mask_b]
    h = (h * 60.0 + degrees) % 360.0
    s = np.where(mx > 0, df / (mx + 1e-8), 0.0)
    v = mx
    # HSV -> RGB
    c = v * s
    hh = h / 60.0
    x = c * (1 - np.abs(hh % 2 - 1))
    m = v - c
    rgb_out = np.zeros_like(rgb_f)
    seg = hh.astype(np.int32) % 6
    for i in range(6):
        sel = seg == i
        if i == 0: rgb_out[sel] = np.stack([c[sel], x[sel], np.zeros_like(c[sel])], axis=1)
        elif i == 1: rgb_out[sel] = np.stack([x[sel], c[sel], np.zeros_like(c[sel])], axis=1)
        elif i == 2: rgb_out[sel] = np.stack([np.zeros_like(c[sel]), c[sel], x[sel]], axis=1)
        elif i == 3: rgb_out[sel] = np.stack([np.zeros_like(c[sel]), x[sel], c[sel]], axis=1)
        elif i == 4: rgb_out[sel] = np.stack([x[sel], np.zeros_like(c[sel]), c[sel]], axis=1)
        else: rgb_out[sel] = np.stack([c[sel], np.zeros_like(c[sel]), x[sel]], axis=1)
    rgb_out = rgb_out + m[:, None]
    rgb_out = np.clip(rgb_out * 255.0, 0, 255).astype(np.uint8)
    arr[opaque, :3] = rgb_out
    return Image.fromarray(arr, mode="RGBA")


# ---------- Dataset ----------


class _PixelSkinDataset(Dataset):
    """Returns (RGB tensor in [-1,1] at 64x64, caption)."""

    def __init__(
        self,
        records: list[dict],
        raw_root: Path,
        resolution: int,
        trigger: str,
        use_category: bool,
        caption_dropout: float,
        seed: int,
        augment_hue: bool = False,
        augment_hue_prob: float = 0.3,
        augment_hue_range: float = 15.0,
    ):
        self.records = records
        self.raw_root = raw_root
        self.resolution = resolution
        self.trigger = trigger
        self.use_category = use_category
        self.caption_dropout = caption_dropout
        self.rng = random.Random(seed)
        self.augment_hue = augment_hue
        self.augment_hue_prob = augment_hue_prob
        self.augment_hue_range = augment_hue_range

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        from src.data.skin_io import load_skin

        r = self.records[idx]
        skin_path = self.raw_root / r["relpath"].replace("\\", "/")
        skin = load_skin(skin_path)

        # Optional hue augmentation (preserves chroma-key magenta on transparent regions)
        if self.augment_hue and self.rng.random() < self.augment_hue_prob:
            shift = self.rng.uniform(-self.augment_hue_range, self.augment_hue_range)
            skin = _hue_shift_rgba(skin, shift)

        rgb = chroma_key_encode(skin)
        if rgb.size != (self.resolution, self.resolution):
            rgb = rgb.resize((self.resolution, self.resolution), Image.NEAREST)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        if self.rng.random() < self.caption_dropout:
            caption = ""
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


# ---------- Min-SNR ----------


def _compute_min_snr_weights(timesteps, alphas_cumprod, gamma: float) -> torch.Tensor:
    alpha = alphas_cumprod[timesteps]
    snr = alpha / (1.0 - alpha)
    weight = torch.minimum(snr, torch.full_like(snr, gamma)) / snr
    return weight


# ---------- Main ----------


def train(cfg: PixelDiffusionConfig, resume_from: Path | None = None) -> None:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from diffusers.optimization import get_scheduler
    from transformers import CLIPTextModel, CLIPTokenizer

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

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
        print(f"[pixel] device={device} mixed_precision={cfg.mixed_precision}")
        print(f"[pixel] resolution={cfg.resolution} batch={cfg.batch_size} "
              f"steps={cfg.train_steps}")
        print(f"[pixel] block_out_channels={cfg.block_out_channels}")

    # ---- Text encoder (frozen) ----
    tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(cfg.clip_model, subfolder="text_encoder")
    text_encoder.requires_grad_(False)

    weight_dtype = (
        torch.bfloat16 if cfg.mixed_precision == "bf16"
        else torch.float16 if cfg.mixed_precision == "fp16"
        else torch.float32
    )
    text_encoder.to(device, dtype=weight_dtype)

    # ---- Build a fresh UNet 2D for pixel-space diffusion ----
    unet = UNet2DConditionModel(
        sample_size=cfg.sample_size,
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        layers_per_block=cfg.layers_per_block,
        block_out_channels=tuple(cfg.block_out_channels),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        cross_attention_dim=cfg.cross_attention_dim,
    )
    unet.to(device, dtype=torch.float32)
    n_params = sum(p.numel() for p in unet.parameters())
    if accelerator.is_main_process:
        print(f"[pixel] UNet params: {n_params/1e6:.1f}M")

    # ---- Noise scheduler ----
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
    )
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)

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
        print(f"[pixel] dataset records: {len(records):,}")

    train_ds = _PixelSkinDataset(
        records=records,
        raw_root=raw_root,
        resolution=cfg.resolution,
        trigger=cfg.trigger,
        use_category=cfg.use_category_token,
        caption_dropout=cfg.caption_dropout,
        seed=cfg.seed,
        augment_hue=cfg.augment_hue,
        augment_hue_prob=cfg.augment_hue_prob,
        augment_hue_range=cfg.augment_hue_range,
    )
    if accelerator.is_main_process and cfg.augment_hue:
        print(f"[pixel] hue augmentation: prob={cfg.augment_hue_prob} "
              f"range=±{cfg.augment_hue_range}deg")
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
                print("[pixel] using bitsandbytes AdamW8bit")
        except Exception as e:
            if accelerator.is_main_process:
                print(f"[pixel] bnb unavailable ({e}); using torch AdamW")

    optimizer = optimizer_cls(unet.parameters(), lr=cfg.learning_rate, weight_decay=1e-2)
    lr_scheduler = get_scheduler(
        cfg.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.lr_warmup_steps,
        num_training_steps=cfg.train_steps,
    )

    unet, optimizer, loader, lr_scheduler = accelerator.prepare(
        unet, optimizer, loader, lr_scheduler
    )

    # ---- EMA ----
    ema_model = None
    if cfg.use_ema:
        from diffusers.training_utils import EMAModel
        ema_model = EMAModel(
            accelerator.unwrap_model(unet).parameters(),
            decay=cfg.ema_decay,
            model_cls=type(accelerator.unwrap_model(unet)),
            model_config=accelerator.unwrap_model(unet).config,
        )
        ema_model.to(device)
        if accelerator.is_main_process:
            print(f"[pixel] EMA enabled (decay={cfg.ema_decay})")

    # ---- Pixel-space face mask ----
    face_mask = None
    if cfg.face_loss_weight and cfg.face_loss_weight != 1.0:
        # Top strip of the 64x64 texture covers head (rows 0..16) + hat is also
        # at rows 0..16 in the wider strip; weight that whole strip.
        h = cfg.resolution
        strip_h = h // 4  # top quarter
        face_mask = torch.ones((1, 1, h, h), dtype=torch.float32, device=device)
        face_mask[:, :, :strip_h, :] = cfg.face_loss_weight
        if accelerator.is_main_process:
            print(f"[pixel] face_loss_weight={cfg.face_loss_weight} "
                  f"(top {strip_h}/{h} pixel rows)")

    # ---- Resume ----
    global_step = 0
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_absolute():
            resume_path = cfg.output_dir / resume_path
        if accelerator.is_main_process:
            print(f"[pixel] resuming from {resume_path}")
        accelerator.load_state(str(resume_path))
        step_marker = resume_path / "step.txt"
        if step_marker.exists():
            global_step = int(step_marker.read_text().strip())
        if accelerator.is_main_process:
            print(f"[pixel] resumed at global_step={global_step}")

    # ---- Train loop ----
    pbar = tqdm(
        total=cfg.train_steps,
        initial=global_step,
        desc="pixel",
        smoothing=0.05,
        disable=not accelerator.is_main_process,
    )
    losses_window: list[float] = []
    t_start = time.time()

    epoch = 0
    while global_step < cfg.train_steps:
        epoch += 1
        for batch in loader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)

                noise = torch.randn_like(pixel_values)
                bs = pixel_values.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bs,), device=device
                ).long()
                noisy = noise_scheduler.add_noise(pixel_values, noise, timesteps)

                with torch.no_grad():
                    tokens = tokenizer(
                        batch["captions"],
                        padding="max_length",
                        max_length=tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    text_emb = text_encoder(tokens.input_ids.to(device))[0]

                model_pred = unet(noisy, timesteps, encoder_hidden_states=text_emb).sample
                target = noise

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                if face_mask is not None:
                    loss = loss * face_mask
                loss = loss.mean(dim=list(range(1, loss.ndim)))

                if cfg.use_min_snr:
                    weights = _compute_min_snr_weights(timesteps, alphas_cumprod, cfg.min_snr_gamma)
                    loss = loss * weights

                loss = loss.mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), cfg.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                pbar.update(1)
                if ema_model is not None:
                    ema_model.step(accelerator.unwrap_model(unet).parameters())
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
                    _save_checkpoint(accelerator, unet, cfg, global_step, ema_model)

                if global_step >= cfg.train_steps:
                    break

                if cfg.time_limit_seconds and (time.time() - t_start) > cfg.time_limit_seconds:
                    if accelerator.is_main_process:
                        print(f"[pixel] time limit reached at step {global_step}; saving.")
                    _save_checkpoint(accelerator, unet, cfg, global_step, ema_model)
                    pbar.close()
                    return

    pbar.close()
    if accelerator.is_main_process:
        _save_unet(accelerator, unet, cfg.output_dir / "final")
        if ema_model is not None:
            _save_ema(unet, ema_model, cfg.output_dir / "final_ema")
        print(f"[pixel] done. saved to {cfg.output_dir / 'final'}")


# ---------- Checkpointing ----------


def _save_unet(accelerator, unet, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(unet)
    unwrapped.save_pretrained(str(out_dir))
    print(f"[ckpt] saved UNet to {out_dir}")


def _save_ema(unet, ema_model, out_dir: Path) -> None:
    """Save EMA-averaged weights as a standalone UNet snapshot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = unet.module if hasattr(unet, "module") else unet
    # Copy current weights, swap in EMA, save, swap back
    ema_model.store(base.parameters())
    ema_model.copy_to(base.parameters())
    base.save_pretrained(str(out_dir))
    ema_model.restore(base.parameters())
    print(f"[ckpt] saved EMA UNet to {out_dir}")


def _save_checkpoint(accelerator, unet, cfg: PixelDiffusionConfig, global_step: int,
                     ema_model=None) -> None:
    step_dir = cfg.output_dir / f"step_{global_step}"
    state_dir = step_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    accelerator.save_state(str(state_dir))
    (state_dir / "step.txt").write_text(str(global_step))

    if accelerator.is_main_process:
        _save_unet(accelerator, unet, step_dir / "unet")
        if ema_model is not None:
            _save_ema(accelerator.unwrap_model(unet), ema_model, step_dir / "unet_ema")
        _prune_old_checkpoints(cfg)


def _prune_old_checkpoints(cfg: PixelDiffusionConfig) -> None:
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
