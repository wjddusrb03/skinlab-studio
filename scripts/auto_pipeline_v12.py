"""Long-running orchestrator for pixel-diffusion v12.

Steps:
  1. Train v12 (7h time-limit, EMA + hue aug + face mask + 25K combined data)
  2. Find the latest checkpoint that landed (step_<N>/unet + unet_ema)
  3. Evaluate the regular and EMA UNet snapshots separately
  4. Quantize both to 16/32/64 colors
  5. Refresh RESULTS.md
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
STATUS = LOGS / "auto_pipeline_v12_status.txt"
CKPT_DIR = ROOT / "checkpoints" / "pixel_v12"


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run(name: str, cmd: list[str]) -> int:
    log = LOGS / f"auto_v12_{name}.log"
    LOGS.mkdir(parents=True, exist_ok=True)
    status(f"START {name}: {' '.join(shlex.quote(c) for c in cmd)}")
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT
        )
    elapsed = time.time() - t0
    status(f"END   {name}: rc={proc.returncode} elapsed={elapsed/60:.1f}min")
    return proc.returncode


def step(name: str, cmd: list[str], allow_fail: bool = False) -> bool:
    rc = run(name, cmd)
    if rc != 0 and not allow_fail:
        status(f"FATAL {name}: aborting (see logs/auto_v12_{name}.log)")
        return False
    return True


def latest_step_dir() -> Path | None:
    """Find the highest step_<N> dir under checkpoints/pixel_v12/."""
    if not CKPT_DIR.exists():
        return None
    candidates = [
        d for d in CKPT_DIR.iterdir()
        if d.is_dir() and d.name.startswith("step_") and (d / "unet").exists()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda d: int(d.name.split("_")[1]))
    return candidates[-1]


def main() -> int:
    status("=== auto_pipeline_v12 START ===")
    UV = ["uv", "run", "python", "-u"]

    # 1. Train v12 (7h time limit)
    if not step("v12_train", UV + [
        "scripts/train_pixel_diffusion.py",
        "--steps", "100000",
        "--batch", "16",
        "--workers", "8",
        "--time-limit", "25200",  # 7 hours
        "--metadata", "data/metadata_v12.jsonl",
        "--output", "checkpoints/pixel_v12",
        "--ema",
        "--augment-hue",
        "--face-weight", "5.0",
    ]):
        return 1

    # 2. Find the latest step folder
    last = latest_step_dir()
    if last is None:
        status("FATAL: no step_<N> folder under checkpoints/pixel_v12/")
        return 2
    status(f"Using checkpoint: {last}")

    # 3. Evaluate regular UNet
    step("v12_eval", UV + [
        "scripts/eval_grid.py",
        "--model-type", "pixel",
        "--lora", str(last / "unet"),
        "--tag", "v12",
    ], allow_fail=True)

    # 4. Evaluate EMA UNet (often more stable)
    if (last / "unet_ema").exists():
        step("v12_ema_eval", UV + [
            "scripts/eval_grid.py",
            "--model-type", "pixel",
            "--lora", str(last / "unet_ema"),
            "--tag", "v12-ema",
        ], allow_fail=True)

    # 5. Quantize both
    for tag in ("v12", "v12-ema"):
        if not (ROOT / "eval" / tag).exists():
            continue
        for n in (16, 32, 64):
            step(f"{tag}_q{n}", UV + [
                "scripts/quantize_eval.py",
                "--src", f"eval/{tag}",
                "--colors", str(n),
            ], allow_fail=True)

    # 6. Refresh RESULTS.md
    step("analyze", UV + ["scripts/auto_analyze.py"], allow_fail=True)

    status("=== auto_pipeline_v12 DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
