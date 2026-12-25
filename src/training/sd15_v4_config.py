"""SD 1.5 enhanced LoRA training configuration (v4 / option Y).

Builds on the v2 config but adds: pixel-art LoRA fuse, larger LoRA, FFN target
modules, v3 metadata + category tokens, Min-SNR loss, wall-clock time limit,
prune bug fix, 8-bit AdamW.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SD15V4Config:
    # Paths
    project_root: Path = Path(".")
    output_dir: Path = Path("checkpoints/sd15_lora_v4")
    metadata_path: Path = Path("data/metadata_v3.jsonl")

    # Models
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    pixel_art_lora: str | None = "kohbanye/pixel-art-style"
    pixel_art_lora_weight: str | None = None  # auto-pick
    fuse_pixel_art: bool = True
    pixel_art_scale: float = 1.0

    # LoRA
    lora_rank: int = 64
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = (
        "to_q", "to_k", "to_v", "to_out.0",
        "proj_in", "proj_out",
        "ff.net.0.proj", "ff.net.2",
    )

    # Optimization
    train_steps: int = 12000
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 300
    max_grad_norm: float = 1.0
    seed: int = 42
    use_min_snr: bool = True
    min_snr_gamma: float = 5.0
    use_8bit_adam: bool = True

    # Precision / device
    mixed_precision: str = "bf16"
    enable_cudnn_benchmark: bool = True
    vae_dtype: str = "bf16"
    dataloader_workers: int = 4

    # Logging / checkpointing
    log_interval: int = 25
    sample_interval: int = 500
    save_interval: int = 500
    keep_last_n_checkpoints: int = 3
    time_limit_seconds: float | None = None

    # Resolution
    resolution: int = 512

    # Caption / trigger
    trigger: str = "mcskin_v1"
    caption_dropout: float = 0.05
    use_category_token: bool = True

    # Face-region weighted loss (v8 experiment)
    # Multiplier applied to per-pixel MSE in the head + hat UV regions.
    # 1.0 = uniform (default v4/v5/v6/v7 behavior); 5.0 = 5x weight on faces.
    face_loss_weight: float = 1.0

    # Face-only training mode (v10 cascaded LoRA).
    # When True, skip the load_skin 64x64 check and treat each input PNG as
    # a pre-extracted face image (e.g. 256x256 from build_face_dataset.py).
    face_mode: bool = False

    # Eval prompts (used for self-eval samples during training)
    eval_prompts: tuple[str, ...] = field(
        default_factory=lambda: (
            "knight, a paladin in shining silver plate armor with red cape",
            "wizard, a sorcerer in deep purple robe with tall pointed hat",
            "ninja, a stealth assassin with neon green hair and black hoodie",
            "casual, a young person in blue jeans and white t-shirt",
        )
    )
