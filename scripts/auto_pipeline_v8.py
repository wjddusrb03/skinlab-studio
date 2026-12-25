"""Long-running orchestrator for v8 — face-weighted loss experiment.

Hypothesis: weighting the per-pixel MSE 5x in the head + hat latent region
during training will spend more model capacity on face detail (eyes, mouth),
addressing the largest current weakness.

Steps:
  1. Train v8 (rank 64, 18K steps, v7 rich data, face_loss_weight=5.0)
  2. Evaluate v8 (8 prompts x 4 seeds)
  3. Quantize v8 to 16/32/64 colors
  4. IP-Adapter sanity demo on v8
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
STATUS = LOGS / "auto_pipeline_v8_status.txt"


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run(name: str, cmd: list[str]) -> int:
    log = LOGS / f"auto_v8_{name}.log"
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
        status(f"FATAL {name}: aborting (see logs/auto_v8_{name}.log)")
        return False
    return True


def main() -> int:
    status("=== auto_pipeline_v8 START ===")
    UV = ["uv", "run", "python", "-u"]

    # 1. v8 training
    if not step("v8_train", UV + [
        "scripts/train_sd15_v4.py",
        "--steps", "18000",
        "--rank", "64",
        "--metadata", "data/metadata_v7_rich.jsonl",
        "--no-fuse-pixel-art",
        "--face-weight", "5.0",
        "--output", "checkpoints/sd15_lora_v8",
    ]):
        return 1

    # 2. v8 evaluation
    if not step("v8_eval", UV + [
        "scripts/eval_grid.py",
        "--model-type", "sd15-v4",
        "--no-pixel-art-lora",
        "--lora", "checkpoints/sd15_lora_v8/final",
        "--tag", "v8",
    ]):
        return 2

    # 3. v8 quantization
    for n in (16, 32, 64):
        step(f"v8_q{n}", UV + [
            "scripts/quantize_eval.py",
            "--src", "eval/v8",
            "--colors", str(n),
        ], allow_fail=True)

    # 4. IP-Adapter demo
    step("ipa_v8", UV + [
        "scripts/ipadapter_demo.py",
        "--lora", "checkpoints/sd15_lora_v8/final",
        "--tag", "v8",
    ], allow_fail=True)

    # 5. refresh RESULTS.md
    step("analyze", UV + ["scripts/auto_analyze.py"], allow_fail=True)

    status("=== auto_pipeline_v8 DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
