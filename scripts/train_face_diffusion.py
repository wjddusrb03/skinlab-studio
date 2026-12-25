"""Train a masked face generator with the deduplicated 3.2 split."""

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts.train_head_views import read_views
from src.models.face_diffusion import FaceDiffusion, complete


def masks(device):
    bank = []
    for y0, y1, x0, x1 in [
        (3, 7, 1, 7),
        (4, 7, 1, 7),
        (4, 6, 1, 7),
        (3, 6, 1, 7),
        (2, 7, 1, 7),
        (3, 8, 1, 7),
        (4, 7, 0, 8),
        (3, 7, 2, 6),
        (2, 6, 0, 8),
    ]:
        mask = torch.zeros(1, 8, 8, device=device)
        mask[:, y0:y1, x0:x1] = 1
        bank.append(mask)
        pair = mask.clone()
        pair[:, 4:6, 3:5] = 0
        bank.append(pair)
    return torch.stack(bank)


@torch.inference_mode()
def assess(net, x):
    errors = []
    generator = torch.Generator(device=x.device).manual_seed(33)
    for batch in x.split(256):
        hole = masks(x.device)[2:3].expand(len(batch), -1, -1, -1)
        flat = (batch * (1 - hole)).sum((2, 3), keepdim=True) / (1 - hole).sum((2, 3), keepdim=True)
        pred = []
        for _ in range(4):
            noise = torch.randn(batch.shape, device=x.device, generator=generator)
            pred.append(complete(net, batch, hole, noise, steps=16))

        def error(a):
            return ((a - batch).abs() * hole).sum((1, 2, 3)) * 127.5 / (3 * hole.sum((1, 2, 3)))

        samples = torch.stack(pred)
        errors.append(
            torch.stack(
                [
                    error(flat),
                    error(samples[0]),
                    error(samples.mean(0)),
                    torch.stack([error(s) for s in samples]).min(0).values,
                ],
                dim=1,
            )
        )
    delta = torch.cat(errors).mean(0)
    return dict(
        n=len(x),
        visible_mean=delta[0].item(),
        single=delta[1].item(),
        mean_of_four=delta[2].item(),
        oracle_best_of_four=delta[3].item(),
    )


def train(folder, out, steps=7200, batch=160):
    torch.manual_seed(33)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    split = {k: v[:, 0].contiguous() for k, v in read_views(folder, dev).items()}
    print({k: len(v) for k, v in split.items()})
    x = split["train"]
    bank = masks(dev)
    out.mkdir(parents=True, exist_ok=False)
    net = FaceDiffusion().to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065, fused=dev == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    for i in range(1, steps + 1):
        target = x[torch.randint(len(x), (batch,), device=dev)]
        if i % 2:
            target = target.flip(-1)
        hole = bank[torch.randint(len(bank), (batch,), device=dev)]
        if i % 3 == 0:
            hole = hole * (torch.rand_like(hole) > 0.21)
        angle = torch.rand((batch, 1, 1, 1), device=dev) * math.pi * 0.5
        e = torch.randn_like(target)
        z = angle.cos() * target + angle.sin() * e
        v = angle.cos() * e - angle.sin() * target
        with torch.autocast(
            device_type=dev,
            dtype=torch.bfloat16,
            enabled=dev == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            vhat = net(z, target, hole, angle)
        loss = ((vhat - v).square() * hole).sum() / (3 * hole.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.01, 1 / i))
        if i % 600 == 0:
            print(i, loss.item(), flush=True)
    if not torch.isfinite(loss):
        raise ValueError("Training diverged")
    save_file(
        {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
        str(out / "face.safetensors"),
        metadata={"version": "3.3"},
    )
    r = dict(
        seed=33,
        version="3.3",
        train=len(x),
        steps=steps,
        batch=batch,
        params=sum(p.numel() for p in net.parameters()),
        mask_xyxy=[1, 4, 7, 7],
        inference_steps=16,
        valid=assess(ema, split["valid"]),
        test=assess(ema, split["test"]),
    )
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf-8")
    print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.folder, args.out)
