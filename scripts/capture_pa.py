"""Capture untouched SDXL outputs for repeatable offline postprocessing experiments."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("eval/capture"))
    parser.add_argument(
        "--lora", default=os.getenv("SKIN_LORA_DIR", "checkpoints/sdxl_lora_pa_v2/final")
    )
    parser.add_argument(
        "--ids", nargs="+", type=int, default=[1, 3, 8, 9, 11, 13, 18, 19, 22, 32, 37, 38]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 1234])
    args = parser.parse_args()
    import torch
    from src.inference.generate_sdxl import load_sdxl_pipeline
    from src.training.preprocess import TRIGGER_PROMPT

    prompts = {
        int(n): t
        for n, _, t, _ in (
            line.split("\t")
            for line in Path("examples/showcase_skins/index.tsv")
            .read_text(encoding="utf-8")
            .splitlines()
            if line[:1].isdigit()
        )
    }
    args.out.mkdir(parents=True, exist_ok=True)
    print("Loading pa_v2", torch.__version__, torch.cuda.get_device_name())
    pipe = load_sdxl_pipeline(lora_dir=args.lora)
    pipe.set_progress_bar_config(disable=True)
    for number in args.ids:
        for seed in args.seeds:
            path = args.out / f"{number:02d}_s{seed}.png"
            if path.exists() and path.with_suffix(".json").exists():
                continue
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            opts = dict(
                prompt=f"{TRIGGER_PROMPT}, {prompts[number]}",
                width=768,
                height=768,
                guidance_scale=7.0,
                num_inference_steps=28,
                negative_prompt="blurry, photo, realistic, smooth shading, anti-aliased",
            )
            with torch.autocast("cuda", dtype=pipe.dtype):
                image = pipe(
                    **opts, generator=torch.Generator(device=pipe.device).manual_seed(seed)
                ).images[0]
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            stats = dict(
                **opts,
                seed=seed,
                seconds=elapsed,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            image.save(path)
            path.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
            print(path, round(elapsed, 2), "s", int(stats["peak_mib"]), "MiB")


if __name__ == "__main__":
    main()
