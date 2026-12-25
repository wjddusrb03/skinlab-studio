"""CLI: train SDXL LoRA for Minecraft skin generation (v3).

Examples:
    # Fresh run, default config
    python scripts/train_sdxl.py

    # Auto-resume from the latest step_<N>/state in the output dir
    python scripts/train_sdxl.py --resume

    # Resume from a specific checkpoint
    python scripts/train_sdxl.py --resume-from checkpoints/sdxl_lora_v3/step_5000/state

    # Quick smoke test
    python scripts/train_sdxl.py --steps 50 --save-interval 25 --output checkpoints/_sdxl_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.sdxl_config import SDXLTrainConfig
from src.training.train_sdxl_lora import find_latest_checkpoint, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, default=None, help="override output_dir")
    p.add_argument("--metadata", type=Path, default=None, help="override metadata path")

    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--accum", type=int, default=None, help="gradient_accumulation_steps")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--resolution", type=int, default=None)

    p.add_argument("--rank", type=int, default=None, help="UNet LoRA rank")
    p.add_argument("--no-text-encoder", action="store_true", help="freeze text encoders")

    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--sample-interval", type=int, default=None)

    p.add_argument(
        "--resume", action="store_true",
        help="auto-resume from latest checkpoint in output_dir",
    )
    p.add_argument(
        "--resume-from", type=Path, default=None,
        help="explicit path to a state directory to resume from",
    )

    p.add_argument("--no-fuse-pixel-art", action="store_true",
                   help="skip fusing the pixel-art LoRA (debugging)")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="force gradient checkpointing on (saves VRAM, slower)")
    p.add_argument("--train-text-encoder", action="store_true",
                   help="train both text encoders too (slower, better text alignment)")
    p.add_argument("--workers", type=int, default=None,
                   help="dataloader num_workers (0 disables multiprocessing)")
    p.add_argument("--time-limit", type=float, default=None,
                   help="wall-clock seconds; graceful stop + checkpoint after this")
    p.add_argument("--caption-mode", choices=["short", "long", "random"], default=None,
                   help="how to use captions: 'short' (caption_short only, legacy), "
                        "'long' (caption_auto only), 'random' (mix per short_caption_prob)")
    p.add_argument("--short-caption-prob", type=float, default=None,
                   help="(only with --caption-mode random) prob of picking short caption per record")
    p.add_argument("--lr-scheduler",
                   choices=["constant", "constant_with_warmup", "cosine",
                            "cosine_with_restarts", "linear", "polynomial"],
                   default=None,
                   help="LR schedule (default cosine). For long runs use cosine_with_restarts.")
    p.add_argument("--lr-num-cycles", type=float, default=None,
                   help="(only with cosine_with_restarts) number of restart cycles")
    p.add_argument("--init-lora-from", type=Path, default=None,
                   help="Warm-start UNet LoRA from this adapter dir "
                        "(should contain adapter_model.safetensors)")
    args = p.parse_args()

    cfg = SDXLTrainConfig()
    cfg.project_root = args.root

    if args.output is not None:
        cfg.output_dir = args.output
    if args.metadata is not None:
        cfg.metadata_path = args.metadata
    if args.steps is not None:
        cfg.train_steps = args.steps
    if args.batch is not None:
        cfg.batch_size = args.batch
    if args.accum is not None:
        cfg.gradient_accumulation_steps = args.accum
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.resolution is not None:
        cfg.resolution = args.resolution
    if args.rank is not None:
        cfg.lora_rank = args.rank
        cfg.lora_alpha = args.rank
    if args.no_text_encoder:
        cfg.train_text_encoder = False
    if args.save_interval is not None:
        cfg.save_interval = args.save_interval
    if args.sample_interval is not None:
        cfg.sample_interval = args.sample_interval
    if args.no_fuse_pixel_art:
        cfg.fuse_pixel_art = False
    if args.grad_checkpoint:
        cfg.gradient_checkpointing = True
    if args.train_text_encoder:
        cfg.train_text_encoder = True
    if args.workers is not None:
        cfg.dataloader_workers = args.workers
    if args.time_limit is not None:
        cfg.time_limit_seconds = args.time_limit
    if args.caption_mode is not None:
        cfg.caption_mode = args.caption_mode
    if args.short_caption_prob is not None:
        cfg.short_caption_prob = args.short_caption_prob
    if args.lr_scheduler is not None:
        cfg.lr_scheduler = args.lr_scheduler
    if args.lr_num_cycles is not None:
        cfg.lr_num_cycles = args.lr_num_cycles
    if args.init_lora_from is not None:
        cfg.init_lora_from = args.init_lora_from

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    resume_from: Path | None = None
    if args.resume_from is not None:
        resume_from = args.resume_from
    elif args.resume:
        resume_from = find_latest_checkpoint(cfg.output_dir)
        if resume_from is None:
            print(f"[cli] no checkpoint found in {cfg.output_dir}, starting fresh")

    if resume_from is not None:
        resume_from = Path(resume_from).resolve()

    train(cfg, resume_from=resume_from)


if __name__ == "__main__":
    main()
