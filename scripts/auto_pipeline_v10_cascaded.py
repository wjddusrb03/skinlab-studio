"""Long-running orchestrator for v10 — cascaded face-LoRA refinement.

Steps:
  1. Build face dataset (head front 8x8 -> 256x256 NEAREST, 15K crops)  ~10min
  2. Train face LoRA (rank 32, 5K steps, 256x256, face_mode)             ~40min
  3. Cascaded eval (v9 base + face LoRA refinement)                      ~10min
  4. Refresh RESULTS.md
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
STATUS = LOGS / "auto_pipeline_v10_status.txt"


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(line + "\n", encoding="utf-8")


def run(name: str, cmd: list[str]) -> int:
    log = LOGS / f"auto_v10_{name}.log"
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
        status(f"FATAL {name}: aborting (see logs/auto_v10_{name}.log)")
        return False
    return True


def main() -> int:
    status("=== auto_pipeline_v10_cascaded START ===")
    UV = ["uv", "run", "python", "-u"]

    # 1. Build face dataset
    if not step("build_face_data", UV + ["scripts/build_face_dataset.py"]):
        return 1

    # 2. Train face LoRA at 256x256, 5K steps, rank 32, face_mode
    if not step("face_lora_train", UV + [
        "scripts/train_sd15_v4.py",
        "--steps", "5000",
        "--rank", "32",
        "--resolution", "256",
        "--metadata", "data/metadata_v10_face.jsonl",
        "--no-fuse-pixel-art",
        "--face-mode",
        "--trigger", "mcface_v10",
        "--output", "checkpoints/sd15_lora_v10_face",
    ]):
        return 2

    # 3. Cascaded evaluation: v9 base + v10 face LoRA
    if not step("v10_cascaded_eval", UV + [
        "scripts/eval_cascaded.py",
        "--base-lora", "checkpoints/sd15_lora_v9/final",
        "--face-lora", "checkpoints/sd15_lora_v10_face/final",
        "--tag", "v10-cascaded",
    ]):
        return 3

    # 4. Refresh RESULTS.md
    step("analyze", UV + ["scripts/auto_analyze.py"], allow_fail=True)

    status("=== auto_pipeline_v10_cascaded DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
