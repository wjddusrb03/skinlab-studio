"""Run the same pa_v2 capture settings with several local PEFT adapters."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from src.inference.generate_sdxl import load_sdxl_pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--adapters",
        type=Path,
        default=Path(os.environ.get("SKIN_LORA_DIR", "checkpoints/sdxl_lora_pa_v2/final")).parents[
            1
        ],
    )
    ap.add_argument(
        "--versions", nargs="+", choices=["v2", "v3", "v4", "v5"], default=["v3", "v4", "v5"]
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--source", type=Path, default=Path("eval/capture"))
    ap.add_argument("--out", type=Path, default=Path("eval/variants"))
    args = ap.parse_args()
    paths = sorted(args.source.glob("*.json"))
    if not paths:
        ap.error("Run scripts.capture_pa first.")
    pipe = None
    for version in args.versions:
        lora = args.adapters / f"sdxl_lora_pa_{version}" / "final"
        with (lora / "unet/adapter_model.safetensors").open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        dest = args.out / version
        dest.mkdir(exist_ok=True, parents=True)
        print(version, digest, flush=True)
        if pipe is None:
            pipe = load_sdxl_pipeline(lora_dir=lora)
        else:
            pipe.unet.load_adapter(str(lora / "unet"), adapter_name=version, is_trainable=False)
            pipe.unet.set_adapter(version)
            pipe.unet.eval()
        print("Active", pipe.unet.active_adapters, flush=True)
        for src in paths:
            rec = json.loads(src.read_text(encoding="utf-8"))
            seed = rec["seed"]
            if seed not in args.seeds:
                continue
            kwargs = {
                k: rec[k]
                for k in (
                    "prompt",
                    "width",
                    "height",
                    "guidance_scale",
                    "num_inference_steps",
                    "negative_prompt",
                )
            }
            item = dict(**kwargs, seed=seed, version=version, sha256=digest)
            target = dest / src.name
            if target.exists():
                old = json.loads(target.read_text(encoding="utf-8"))
                if not all(old[k] == v for k, v in item.items()):
                    raise ValueError(f"Stale capture at {target}")
                if target.with_suffix(".png").exists():
                    continue
            torch.cuda.synchronize()
            start = perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=pipe.dtype):
                image = pipe(
                    **kwargs, generator=torch.Generator(device=pipe.device).manual_seed(seed)
                ).images[0]
            torch.cuda.synchronize()
            item["seconds"] = perf_counter() - start
            image.save(target.with_suffix(".png"))
            target.write_text(json.dumps(item, indent=2), encoding="utf-8")
            print(version, src.stem, round(item["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
