"""CLI: train pixel-space diffusion model from scratch.

Examples:
    python scripts/train_pixel_diffusion.py
    python scripts/train_pixel_diffusion.py --resume
    python scripts/train_pixel_diffusion.py --steps 100 --output checkpoints/_pixel_smoke
    python scripts/train_pixel_diffusion.py --time-limit 21600  # 6h session
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.pixel_diffusion_config import PixelDiffusionConfig
from src.training.train_pixel_diffusion import find_latest_checkpoint, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--metadata", type=Path, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--time-limit", type=float, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--channels", type=int, nargs="+", default=None,
                   help="block_out_channels override, e.g. 96 192 256 256")
    p.add_argument("--ema", action="store_true", help="enable EMA of UNet weights")
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--augment-hue", action="store_true", help="enable hue augmentation")
    p.add_argument("--face-weight", type=float, default=None,
                   help="multiplier on top-strip pixel MSE (head+hat)")
    args = p.parse_args()

    cfg = PixelDiffusionConfig()
    cfg.project_root = args.root
    if args.output is not None:
        cfg.output_dir = args.output
    if args.metadata is not None:
        cfg.metadata_path = args.metadata
    if args.steps is not None:
        cfg.train_steps = args.steps
    if args.batch is not None:
        cfg.batch_size = args.batch
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.save_interval is not None:
        cfg.save_interval = args.save_interval
    if args.workers is not None:
        cfg.dataloader_workers = args.workers
    if args.time_limit is not None:
        cfg.time_limit_seconds = args.time_limit
    if args.channels is not None:
        cfg.block_out_channels = tuple(args.channels)
    if args.ema:
        cfg.use_ema = True
    if args.ema_decay is not None:
        cfg.ema_decay = args.ema_decay
    if args.augment_hue:
        cfg.augment_hue = True
    if args.face_weight is not None:
        cfg.face_loss_weight = args.face_weight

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
