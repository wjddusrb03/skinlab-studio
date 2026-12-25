"""CLI: train a LoRA on SD 1.5 for Minecraft skin generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.config import TrainConfig
from src.training.train_lora import train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, default=Path("checkpoints/sd15_lora_v1"))
    p.add_argument("--base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    p.add_argument("--require-outer", action="store_true")
    p.add_argument("--sample-interval", type=int, default=250)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = TrainConfig(
        project_root=args.root,
        output_dir=args.output,
        base_model=args.base_model,
        train_steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        mixed_precision=args.mixed_precision,
        require_outer=args.require_outer,
        sample_interval=args.sample_interval,
        save_interval=args.save_interval,
        seed=args.seed,
    )
    train(cfg)


if __name__ == "__main__":
    main()
