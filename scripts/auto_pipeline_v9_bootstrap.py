"""Long-running orchestrator for v9 — self-distillation / bootstrap.

Steps:
  1. Generate ~10K synthetic skins with v8 (batch 8, q32 applied) → ~2h
  2. Filter to best 5K + merge with v7 rich 3K → metadata_v9_bootstrap.jsonl
  3. Train v9 (rank 64, face-weight 5.0, 18K steps, on bootstrap dataset) → ~3h
  4. Evaluate v9 + quantize variants
  5. IP-Adapter demo on v9
  6. Refresh RESULTS.md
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
STATUS = LOGS / "auto_pipeline_v9_status.txt"


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run(name: str, cmd: list[str]) -> int:
    log = LOGS / f"auto_v9_{name}.log"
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
        status(f"FATAL {name}: aborting (see logs/auto_v9_{name}.log)")
        return False
    return True


def main() -> int:
    status("=== auto_pipeline_v9_bootstrap START ===")
    UV = ["uv", "run", "python", "-u"]

    # 1. Generate synthetic skins with v8
    if not step("bootstrap_gen", UV + [
        "scripts/bootstrap_generate.py",
        "--target-prompts", "500",
        "--seeds-per-prompt", "20",   # ~10K total
        "--batch-size", "8",
        "--steps", "20",
    ]):
        return 1

    # 2. Build v9 dataset (filter synth + merge rich)
    if not step("build_v9_data", UV + ["scripts/build_v9_dataset.py"]):
        return 2

    # 3. Train v9
    if not step("v9_train", UV + [
        "scripts/train_sd15_v4.py",
        "--steps", "18000",
        "--rank", "64",
        "--metadata", "data/metadata_v9_bootstrap.jsonl",
        "--no-fuse-pixel-art",
        "--face-weight", "5.0",
        "--output", "checkpoints/sd15_lora_v9",
    ]):
        return 3

    # 4. Evaluate v9
    if not step("v9_eval", UV + [
        "scripts/eval_grid.py",
        "--model-type", "sd15-v4",
        "--no-pixel-art-lora",
        "--lora", "checkpoints/sd15_lora_v9/final",
        "--tag", "v9",
    ]):
        return 4

    # 5. Quantize v9
    for n in (16, 32, 64):
        step(f"v9_q{n}", UV + [
            "scripts/quantize_eval.py",
            "--src", "eval/v9",
            "--colors", str(n),
        ], allow_fail=True)

    # 6. IP-Adapter demo
    step("ipa_v9", UV + [
        "scripts/ipadapter_demo.py",
        "--lora", "checkpoints/sd15_lora_v9/final",
        "--tag", "v9",
    ], allow_fail=True)

    # 7. refresh RESULTS.md
    step("analyze", UV + ["scripts/auto_analyze.py"], allow_fail=True)

    status("=== auto_pipeline_v9_bootstrap DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
