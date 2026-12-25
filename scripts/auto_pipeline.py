"""Long-running orchestrator for overnight v5 + v6 + analysis.

Steps (each is a separate child process; output goes to logs/auto_<step>.log):
  1.  build v6 dataset (data/metadata_v6_simple.jsonl)
  2.  train v5 (rank 128, 20K steps, full data)
  3.  train v6 (rank 64,  15K steps, simple-only data)
  4.  evaluate v5 (8 prompts x 4 seeds)
  5.  quantize v5 to 16/32/64 colors
  6.  evaluate v6
  7.  quantize v6 to 16/32/64 colors
  8.  run auto_analyze.py to write RESULTS.md

A single-line status file `logs/auto_pipeline_status.txt` is updated at every
step transition so a quick `cat` shows where we are.

Usage:
    PYTHONPATH=. uv run python scripts/auto_pipeline.py > logs/auto_pipeline.log 2>&1 &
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
STATUS = LOGS / "auto_pipeline_status.txt"


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run(name: str, cmd: list[str]) -> int:
    log = LOGS / f"auto_{name}.log"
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
        status(f"FATAL {name}: aborting pipeline (see logs/auto_{name}.log)")
        return False
    return True


def main() -> int:
    status("=== auto_pipeline START ===")

    UV = ["uv", "run", "python", "-u"]

    # 1. v6 dataset
    if not step("build_v6", UV + ["scripts/build_v6_dataset.py"]):
        return 1

    # 2. v5 training (rank 128, 20K steps)
    if not step("v5_train", UV + [
        "scripts/train_sd15_v4.py",
        "--steps", "20000",
        "--rank", "128",
        "--no-fuse-pixel-art",
        "--output", "checkpoints/sd15_lora_v5",
    ]):
        return 2

    # 3. v6 training (rank 64, 15K, simple-data)
    if not step("v6_train", UV + [
        "scripts/train_sd15_v4.py",
        "--steps", "15000",
        "--metadata", "data/metadata_v6_simple.jsonl",
        "--no-fuse-pixel-art",
        "--output", "checkpoints/sd15_lora_v6",
    ]):
        return 3

    # 4. v5 evaluation
    if not step("v5_eval", UV + [
        "scripts/eval_grid.py",
        "--model-type", "sd15-v4",
        "--no-pixel-art-lora",
        "--lora", "checkpoints/sd15_lora_v5/final",
        "--tag", "v5",
    ]):
        return 4

    # 5. v5 quantization variants
    for n in (16, 32, 64):
        step(f"v5_q{n}", UV + [
            "scripts/quantize_eval.py",
            "--src", "eval/v5",
            "--colors", str(n),
        ], allow_fail=True)

    # 6. v6 evaluation
    if not step("v6_eval", UV + [
        "scripts/eval_grid.py",
        "--model-type", "sd15-v4",
        "--no-pixel-art-lora",
        "--lora", "checkpoints/sd15_lora_v6/final",
        "--tag", "v6",
    ]):
        return 6

    # 7. v6 quantization variants
    for n in (16, 32, 64):
        step(f"v6_q{n}", UV + [
            "scripts/quantize_eval.py",
            "--src", "eval/v6",
            "--colors", str(n),
        ], allow_fail=True)

    # 8. analysis
    step("analyze", UV + ["scripts/auto_analyze.py"], allow_fail=True)

    status("=== auto_pipeline DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
