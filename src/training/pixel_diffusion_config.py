"""Pixel diffusion training configuration (v11+).

Bypasses the SD 1.5 VAE entirely. Trains a small UNet 2D directly on 64x64
chroma-key encoded RGB images. Each pixel is a real coordinate the model can
attend to — no 8x downsample, no information loss.

Text conditioning reuses the SD 1.5 CLIP-L text encoder (frozen) so prompts
work the same as the LoRA experiments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PixelDiffusionConfig:
    # Paths
    project_root: Path = Path(".")
    output_dir: Path = Path("checkpoints/pixel_v11")
    metadata_path: Path = Path("data/metadata_v9_bootstrap.jsonl")

    # Text encoder (reused from SD 1.5 cache)
    clip_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"

    # UNet architecture (instantiated via diffusers UNet2DConditionModel)
    in_channels: int = 3
    out_channels: int = 3
    layers_per_block: int = 2
    block_out_channels: tuple[int, ...] = (128, 256, 384, 384)
    cross_attention_dim: int = 768  # CLIP-L hidden size
    sample_size: int = 64

    # Optimization
    train_steps: int = 50000
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    seed: int = 42
    use_min_snr: bool = True
    min_snr_gamma: float = 5.0
    use_8bit_adam: bool = True

    # Precision / device
    mixed_precision: str = "bf16"
    enable_cudnn_benchmark: bool = True
    dataloader_workers: int = 4

    # Logging / checkpointing
    log_interval: int = 50
    sample_interval: int = 1000
    save_interval: int = 1000
    keep_last_n_checkpoints: int = 3
    time_limit_seconds: float | None = None

    # Caption / trigger
    trigger: str = "mcskin_v1"
    caption_dropout: float = 0.1   # higher than LoRA: helps unconditional path
    use_category_token: bool = True

    # Resolution (native 64x64)
    resolution: int = 64

    # v12 enhancements
    use_ema: bool = False                # EMA of UNet weights (decay 0.9999)
    ema_decay: float = 0.9999
    augment_hue: bool = False            # 30% chance hue shift +/-15 degrees
    augment_hue_prob: float = 0.3
    augment_hue_range: float = 15.0      # degrees
    face_loss_weight: float = 1.0        # multiplier on top-strip pixels (head+hat)

    # Eval prompts for inline samples
    eval_prompts: tuple[str, ...] = field(
        default_factory=lambda: (
            "knight, a paladin in shining silver plate armor with red cape",
            "wizard, a sorcerer in deep purple robe with tall pointed hat",
            "ninja, a stealth assassin with neon green hair and black hoodie",
            "casual, a young person in blue jeans and white t-shirt",
        )
    )
