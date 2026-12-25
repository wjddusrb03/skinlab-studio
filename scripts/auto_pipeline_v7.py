"""Long-running orchestrator for v7 + IP-Adapter integration.

Steps:
  1.  build v7 dataset (data/metadata_v7_rich.jsonl, ~3K rich-caption skins)
  2.  train v7 (rank 64, 18K steps, rich data)
  3.  evaluate v7 (8 prompts x 4 seeds)
  4.  quantize v7 to 16/32/64 colors
  5.  IP-Adapter sanity demo on v6 (existing, fast) and v7 (fresh)
  6.  re-run auto_analyze.py to refresh RESULTS.md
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
STATUS = LOGS / "auto_pipeline_v7_status.txt"


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run(name: str, cmd: list[str]) -> int:
    log = LOGS / f"auto_v7_{name}.log"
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
        status(f"FATAL {name}: aborting (see logs/auto_v7_{name}.log)")
        return False
    return True


def main() -> int:
    status("=== auto_pipeline_v7 START ===")
    UV = ["uv", "run", "python", "-u"]

    # 1. v7 dataset
    if not step("build_v7", UV + ["scripts/build_v7_dataset.py"]):
        return 1

    # 2. v7 training (rank 64, 18K, rich data)
    if not step("v7_train", UV + [
        "scripts/train_sd15_v4.py",
        "--steps", "18000",
        "--rank", "64",
        "--metadata", "data/metadata_v7_rich.jsonl",
        "--no-fuse-pixel-art",
        "--output", "checkpoints/sd15_lora_v7",
    ]):
        return 2

    # 3. v7 evaluation
    if not step("v7_eval", UV + [
        "scripts/eval_grid.py",
        "--model-type", "sd15-v4",
        "--no-pixel-art-lora",
        "--lora", "checkpoints/sd15_lora_v7/final",
        "--tag", "v7",
    ]):
        return 3

    # 4. v7 quantization
    for n in (16, 32, 64):
        step(f"v7_q{n}", UV + [
            "scripts/quantize_eval.py",
            "--src", "eval/v7",
            "--colors", str(n),
        ], allow_fail=True)

    # 5. IP-Adapter demos (v6 and v7)
    step("ipa_v6", UV + [
        "scripts/ipadapter_demo.py",
        "--lora", "checkpoints/sd15_lora_v6/final",
        "--tag", "v6",
    ], allow_fail=True)

    step("ipa_v7", UV + [
        "scripts/ipadapter_demo.py",
        "--lora", "checkpoints/sd15_lora_v7/final",
        "--tag", "v7",
    ], allow_fail=True)

    # 6. refresh RESULTS.md
    step("analyze", UV + ["scripts/auto_analyze.py"], allow_fail=True)

    status("=== auto_pipeline_v7 DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
