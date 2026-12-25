"""Replay the pa_v2 capture prompts with the native Gepo preset on CUDA."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.inference.finish import audit
from src.inference.gepo import load_gepo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=Path("checkpoints/gepo"))
    ap.add_argument("--capture", type=Path, default=Path("eval/capture"))
    ap.add_argument("--out", type=Path, default=Path("eval/gepo"))
    ap.add_argument("--guidance", type=float, default=5.0)
    args = ap.parse_args()
    records = sorted(args.capture.glob("*.json"))
    if not records:
        ap.error("Run scripts.capture_pa first")
    import torch

    args.out.mkdir(parents=True, exist_ok=True)
    pipe = load_gepo(args.model_dir)
    for path in records:
        info = json.loads(path.read_text(encoding="utf-8"))
        prompt = info["prompt"].removeprefix("mcskin_v1, ")
        dst = args.out / path.stem
        if dst.with_suffix(".json").exists():
            prior = json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))
            if (
                prior["prompt"] != prompt
                or prior["seed"] != info["seed"]
                or prior["guidance_scale"] != args.guidance
            ):
                raise ValueError("Capture changed, use a fresh --out directory")
            if dst.with_suffix(".png").is_file():
                continue
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        raw, skin, meta = pipe.sample(prompt, "steve", info["seed"], guidance_scale=args.guidance)
        torch.cuda.synchronize()
        meta.update(
            seconds=perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            raw_audit=audit(raw),
            final_audit=audit(skin),
        )
        raw.save(dst.with_suffix(".raw.png"))
        skin.save(dst.with_suffix(".png"))
        dst.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(path.stem, round(meta["seconds"], 3), int(meta["peak_mib"]))


if __name__ == "__main__":
    main()
