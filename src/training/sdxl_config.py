"""SDXL LoRA training configuration for v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SDXLTrainConfig:
    # Paths
    project_root: Path = Path(".")
    output_dir: Path = Path("checkpoints/sdxl_lora_v3")
    metadata_path: Path = Path("data/metadata_v3.jsonl")

    # Models
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    pixel_art_lora: str | None = "nerijs/pixel-art-xl"
    pixel_art_lora_weight: str | None = "pixel-art-xl.safetensors"
    fuse_pixel_art: bool = True
    vae_override: str | None = "madebyollin/sdxl-vae-fp16-fix"

    # LoRA
    lora_rank: int = 64
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = (
        "to_q", "to_k", "to_v", "to_out.0",
        "proj_in", "proj_out",
        "ff.net.0.proj", "ff.net.2",
    )
    train_text_encoder: bool = False
    text_encoder_lora_rank: int = 32
    # Optional: initialize the UNet LoRA weights from an existing PEFT adapter
    # before training begins (fresh LR schedule + optimizer state, but warm-start
    # weights). Used for pa_v5 which builds on pa_v2's face learning while
    # absorbing v17's structured caption signal.
    init_lora_from: Path | None = None

    # Optimization
    train_steps: int = 20000
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    text_encoder_lr: float = 5e-5
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 500
    # For cosine_with_restarts: number of LR restarts within training. Higher =
    # more aggressive restarts (more chances to escape local minima, but each
    # cycle has lower peak LR). 3-4 is typical for long runs.
    lr_num_cycles: float = 3.0
    max_grad_norm: float = 1.0
    seed: int = 42
    use_min_snr: bool = True
    min_snr_gamma: float = 5.0

    # Precision / device
    mixed_precision: str = "bf16"
    gradient_checkpointing: bool = True   # 16GB VRAM safety; OFF triggers swap
    enable_xformers: bool = True          # try xformers; falls back to SDPA on failure
    enable_cudnn_benchmark: bool = True   # autotune kernels (helps Blackwell)
    use_8bit_adam: bool = True            # bitsandbytes AdamW8bit (~50% optimizer mem)
    vae_dtype: str = "bf16"
    dataloader_workers: int = 4

    # Logging / checkpointing
    log_interval: int = 25
    sample_interval: int = 1000
    save_interval: int = 500
    keep_last_n_checkpoints: int = 3
    time_limit_seconds: float | None = None  # graceful stop after this wall-clock time

    # Resolution
    resolution: int = 768

    # Caption / trigger
    trigger: str = "mcskin_v1"
    caption_dropout: float = 0.05  # CFG via caption dropout
    use_category_token: bool = True
    # Caption mode: "short" = caption_short only (legacy v3), "long" = caption_auto only,
    # "random" = pick short with prob `short_caption_prob`, else long. Hybrid is robust to
    # both short user prompts and long descriptive prompts.
    caption_mode: str = "short"
    short_caption_prob: float = 0.7
    long_caption_max_chars: int = 250

    # Eval prompts
    eval_prompts: tuple[str, ...] = field(
        default_factory=lambda: (
            "knight, a paladin in shining silver plate armor with red cape",
            "wizard, a sorcerer in deep purple robe with tall pointed hat",
            "ninja, a stealth assassin with neon green hair and black hoodie",
            "casual, a young person in blue jeans and white t-shirt",
        )
    )
