"""Pilot a reference-conditioned SDXL LoRA on frozen pa_v4 and IP-Adapter Plus."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from src.inference.generate_sdxl import load_sdxl_pipeline
from src.models.paired_lora import attach, fingerprint, save_adapter


def train(cache, base, out, steps=320, seed=27, lr=0.00012):
    torch.manual_seed(seed)
    data = load_file(str(cache), device="cpu")
    train_idx = torch.where(data["train"])[0].tolist()
    valid_idx = torch.where(~data["train"])[0].tolist()
    if not train_idx or not valid_idx or not 0 < steps <= len(train_idx):
        raise ValueError("Use 1 to N steps, with both splits present")
    resolution = data["latents"].shape[-1] * 8
    base_hash = fingerprint(base)
    pipe = load_sdxl_pipeline(
        lora_dir=base, enable_ip_adapter=True, ip_adapter_scale=0.4, device="cpu"
    )
    unet = pipe.unet
    alpha = pipe.scheduler.alphas_cumprod.float().cuda()
    if pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError("Expected epsilon prediction")
    del pipe
    gc.collect()
    unet.requires_grad_(False).to("cuda")
    unet.enable_gradient_checkpointing()
    layers = attach(unet)
    params = [p for p in unet.parameters() if p.requires_grad]
    assert len(params) == len(layers) * 2
    optimizer = torch.optim.AdamW(params, lr=lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr * 0.1)
    out.mkdir(parents=True, exist_ok=False)
    time_ids = torch.tensor(
        [[resolution, resolution, 0, 0, resolution, resolution]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    report = dict(
        steps=steps,
        seed=seed,
        rank=8,
        resolution=resolution,
        train=len(train_idx),
        valid=len(valid_idx),
        parameters=sum(p.numel() for p in params),
        layers=len(layers),
        device=torch.cuda.get_device_name(),
        learning_rate=lr,
        ip_scale=0.4,
        base=base_hash,
    )
    print(report, flush=True)
    start = perf_counter()

    def loss(i, t, gen):
        def take(k):
            return data[k][i : i + 1].cuda()

        x = take("latents").float()
        noise = torch.randn(x.shape, device="cuda", generator=gen)
        a = alpha[t].reshape(-1, 1, 1, 1)
        noisy = (a.sqrt() * x + (1 - a).sqrt() * noise).bfloat16()
        added = dict(time_ids=time_ids, text_embeds=take("pooled"), image_embeds=[take("image")])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(
                noisy, t, encoder_hidden_states=take("text"), added_cond_kwargs=added
            ).sample
        return torch.nn.functional.mse_loss(pred.float(), noise)

    @torch.no_grad()
    def validation():
        unet.eval()
        gen = torch.Generator(device="cuda").manual_seed(2000 + seed)
        errors = []
        for j, i in enumerate(valid_idx):
            t = torch.tensor([100 + (j % 8) * 110], device="cuda")
            errors.append(loss(i, t, gen).item())
        unet.train()
        return errors

    report["before"] = validation()
    print("validation before", sum(report["before"]) / len(valid_idx), flush=True)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    window = []
    for step, i in enumerate(train_idx[:steps], 1):
        optimizer.zero_grad(set_to_none=True)
        t = torch.randint(0, len(alpha), (1,), device="cuda", generator=gen)
        snr = alpha[t] / (1 - alpha[t])
        value = loss(i, t, gen)
        (value * (5 / snr).clamp(max=1).mean()).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        sched.step()
        window.append(value.detach())
        if step == 1 or step % 20 == 0 or step == steps:
            print(
                "step",
                step,
                "mse",
                round(torch.stack(window).mean().item(), 5),
                "seconds",
                round(perf_counter() - start, 1),
                "peak MiB",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
            window.clear()
        if step in (80, 160) and step < steps:
            save_adapter(layers, out / f"step_{step}.safetensors", base_hash)
    report["after"] = validation()
    for k in ["before", "after"]:
        report["mean_" + k] = sum(report[k]) / len(valid_idx)
    report["seconds"] = perf_counter() - start
    report["peak_MiB"] = torch.cuda.max_memory_allocated() // 2**20
    save_adapter(layers, out / "paired.safetensors", base_hash)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("validation", report["mean_before"], report["mean_after"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("pa_v4", type=Path)
    p.add_argument("--output", type=Path, default=Path("checkpoints/paired_v27"))
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--seed", type=int, default=27)
    args = p.parse_args()
    train(args.cache, args.pa_v4, args.output, args.steps, args.seed)
