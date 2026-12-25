"""Training configuration for SD 1.5 LoRA fine-tuning on skins."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    # Paths
    project_root: Path = Path(".")
    output_dir: Path = Path("checkpoints/sd15_lora_v1")

    # Base model
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    revision: str | None = None

    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 16
    lora_target_modules: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")

    # Optimization
    train_steps: int = 5000
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 200
    max_grad_norm: float = 1.0
    seed: int = 42

    # Precision / device
    mixed_precision: str = "bf16"  # 'no' | 'fp16' | 'bf16'

    # Logging / checkpointing
    log_interval: int = 25
    sample_interval: int = 250  # generate eval samples every N steps
    save_interval: int = 1000

    # Eval prompts (used to generate samples during training)
    eval_prompts: tuple[str, ...] = field(
        default_factory=lambda: (
            "mcskin_v1, a knight in shining silver armor with red cape",
            "mcskin_v1, a wizard with purple robe and tall pointed hat",
            "mcskin_v1, a cyberpunk ninja with neon green hair and black hoodie",
            "mcskin_v1, a casual character in blue jeans and white t-shirt",
        )
    )

    # Resolution
    resolution: int = 512

    # Dataset filtering
    require_outer: bool = False
    model_filter: str | None = None
    holdout_size: int = 200
