"""CLI: SD 1.5 enhanced LoRA training (v4 / option Y).

Examples:
    # Fresh run, default config (12K steps, full session)
    python scripts/train_sd15_v4.py

    # Auto-resume
    python scripts/train_sd15_v4.py --resume

    # 50-step smoke test
    python scripts/train_sd15_v4.py --steps 50 --save-interval 25 --output checkpoints/_v4_smoke

    # Time-limited session (4 hours)
    python scripts/train_sd15_v4.py --time-limit 14400
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.sd15_v4_config import SD15V4Config
from src.training.train_sd15_v4 import find_latest_checkpoint, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--metadata", type=Path, default=None)

    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--rank", type=int, default=None)

    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--sample-interval", type=int, default=None)

    p.add_argument("--resume", action="store_true",
                   help="auto-resume from latest checkpoint in output_dir")
    p.add_argument("--resume-from", type=Path, default=None)

    p.add_argument("--no-fuse-pixel-art", action="store_true")
    p.add_argument("--pixel-art-lora", default=None,
                   help="HF id or path of SD 1.5 pixel-art LoRA to fuse")
    p.add_argument("--no-8bit-adam", action="store_true")
    p.add_argument("--no-min-snr", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--time-limit", type=float, default=None)
    p.add_argument("--face-weight", type=float, default=None,
                   help="MSE multiplier on head/hat latent region (1.0=off, 5.0=v8 default)")
    p.add_argument("--face-mode", action="store_true",
                   help="train on pre-extracted face crops (skips 64x64 skin load check)")
    p.add_argument("--trigger", default=None,
                   help="override trigger token (default: mcskin_v1)")
    args = p.parse_args()

    cfg = SD15V4Config()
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
    if args.save_interval is not None:
        cfg.save_interval = args.save_interval
    if args.sample_interval is not None:
        cfg.sample_interval = args.sample_interval
    if args.no_fuse_pixel_art:
        cfg.fuse_pixel_art = False
    if args.pixel_art_lora is not None:
        cfg.pixel_art_lora = args.pixel_art_lora
    if args.no_8bit_adam:
        cfg.use_8bit_adam = False
    if args.no_min_snr:
        cfg.use_min_snr = False
    if args.workers is not None:
        cfg.dataloader_workers = args.workers
    if args.time_limit is not None:
        cfg.time_limit_seconds = args.time_limit
    if args.face_weight is not None:
        cfg.face_loss_weight = args.face_weight
    if args.face_mode:
        cfg.face_mode = True
    if args.trigger is not None:
        cfg.trigger = args.trigger

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    resume_from: Path | None = None
    if args.resume_from is not None:
        resume_from = args.resume_from
    elif args.resume:
        resume_from = find_latest_checkpoint(cfg.output_dir)
        if resume_from is None:
            print(f"[cli] no checkpoint found in {cfg.output_dir}, starting fresh")

    train(cfg, resume_from=resume_from)


if __name__ == "__main__":
    main()
