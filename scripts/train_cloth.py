"""Train an optional value-restoration model on the existing grouped front split."""

import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from scripts.train_front_detail import split_data
from src.models.cloth_tone import ClothTone, flatten_tones


@torch.inference_mode()
def measure(net, split):
    errors = torch.zeros(3, device=split.device)
    for x in split.split(128):
        x = x * net.coords[:, :1]
        guide = flatten_tones(x, net.mask, 0.85)
        results = [guide, (guide + net(guide)).clamp(-1, 1), (x + net(x)).clamp(-1, 1)]
        for i, result in enumerate(results):
            errors[i] += ((result - x).abs() * net.mask).sum()
    mae = errors * 127.5 / (net.mask.sum() * 3 * len(split))
    return dict(
        n=len(split),
        flat_mae=mae[0].item(),
        restored_mae=mae[1].item(),
        clean_change_mae=mae[2].item(),
    )


def train(data, out, steps=2800, batch=96):
    torch.manual_seed(31)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = split_data(data, device)
    net = ClothTone().to(device, memory_format=torch.channels_last)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    x = sets["train"] * net.coords[:, :1]
    out.mkdir(parents=True, exist_ok=False)
    for i in range(1, steps + 1):
        target = x[torch.randint(len(x), (batch,), device=device)]
        target = torch.where(
            torch.rand((batch, 1, 1, 1), device=device) < 0.5, target.flip(3), target
        )
        amount = torch.rand((batch, 1, 1, 1), device=device)
        amount = torch.where(amount < 0.12, 0.0, 0.6 + 0.4 * amount)
        guide = flatten_tones(target, net.mask, amount)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            delta = net(guide)
            error = delta - (target - guide).mean(1, keepdim=True)
            loss = error.square().mean() * 1000
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), max(1 / i, 0.015))
        if i == 1 or i % 500 == 0:
            print(i, loss.item(), flush=True)
    report = dict(
        version="3.1",
        steps=steps,
        batch=batch,
        seed=31,
        params=sum(p.numel() for p in net.parameters()),
        train=len(x),
        valid=measure(avg, sets["valid"]),
        test=measure(avg, sets["test"]),
    )
    print(report, flush=True)
    if not torch.isfinite(torch.tensor(report["test"]["restored_mae"])):
        raise ValueError("Training diverged")
    save_file(
        {k: v.contiguous().cpu() for k, v in avg.state_dict().items()},
        str(out / "cloth.safetensors"),
        metadata={"version": "3.1"},
    )
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    train(args.data, args.out)
