"""Compare conditional flow matching and deterministic regression on the same split."""

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from scripts.curate_parts import family
from src.models.front_detail import FrontDetail, coarsen, generate, objective


def split_data(folder, device):
    with np.load(folder / "parts.npz", allow_pickle=False) as data:
        fronts = data["front"]
    records = [
        json.loads(line)
        for line in (folder / "parts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(records) != len(fronts) or len(set(row["group"] for row in records)) != len(records):
        raise ValueError("Expected one aligned example per unique group")
    if fronts.dtype != np.uint8 or fronts.shape[1:] != (32, 16, 3):
        raise ValueError("Expected 16x32 RGB front projections")
    if any(
        row["group"] != family(view) or row["split"] not in {"train", "valid", "test"}
        for view, row in zip(fronts, records, strict=True)
    ):
        raise ValueError("Misaligned projections or invalid split")
    x = torch.from_numpy(fronts).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1
    splits = {}
    for name in ("train", "valid", "test"):
        indices = [i for i, row in enumerate(records) if row["split"] == name]
        if not indices:
            raise ValueError(f"Empty split {name}")
        splits[name] = x[indices]
    return splits


@torch.inference_mode()
def metrics(model, data, method):
    region_masks = model.mask.repeat(4, 1, 1, 1)
    region_masks[1, :, 8:] = 0
    region_masks[2, :, :8] = 0
    region_masks[2, :, 20:] = 0
    region_masks[3, :, :20] = 0
    errors = []
    gradients = []
    for j, clean in enumerate(data.split(128)):
        goal = clean * model.mask
        guide = coarsen(goal)
        out = guide if method == "nearest" else generate(model, guide, method, 2026 + j)
        diff = (out - goal).abs().mean(1, keepdim=True) * 127.5
        errors.append(
            (diff[:, None] * region_masks[None]).sum((2, 3, 4)) / region_masks.sum((1, 2, 3))
        )
        # Difference in local horizontal contrast. Exclude silhouette edges.
        valid = model.mask[:, :, :, 1:] * model.mask[:, :, :, :-1]
        delta = (out.diff(dim=3).abs() - goal.diff(dim=3).abs()).abs().mean(1, keepdim=True)
        gradients.append((delta * valid).sum((1, 2, 3)) * 127.5 / valid.sum())
    scores = torch.cat(errors).cpu().numpy()
    return dict(
        zip(("all", "head", "coat", "legs"), map(float, scores.mean(0))),
        edge=float(torch.cat(gradients).mean()),
        n=len(data),
    )


def train(folder, out, method, steps, batch, seed):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FrontDetail().to(device, memory_format=torch.channels_last)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    splits = split_data(folder, device)
    x = splits["train"] * model.mask
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00006)
    out.mkdir(exist_ok=True, parents=True)
    report = dict(
        method=method,
        params=sum(p.numel() for p in model.parameters()),
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        seed=seed,
        steps=steps,
        batch=batch,
        train=len(x),
        validation=len(splits["valid"]),
    )
    print(report, flush=True)
    start = time.perf_counter()
    for i in range(1, steps + 1):
        target = x[torch.randint(len(x), (batch,), device=device)]
        target = torch.where(
            torch.rand((batch, 1, 1, 1), device=device) < 0.5, target.flip(3), target
        )
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = objective(model, target, method)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(avg.parameters()), list(model.parameters()), max(0.012, 1 / i)
            )
        if i in (10, 100, steps) or i % 500 == 0:
            print(i, round(loss.item(), 6), round(time.perf_counter() - start, 1), flush=True)
    report["valid"] = metrics(avg, splits["valid"], method)
    report["test"] = metrics(avg, splits["test"], method)
    report["baseline"] = metrics(avg, splits["test"], "nearest")
    print(report, flush=True)
    if not np.isfinite(report["test"]["all"]):
        raise ValueError("Nonfinite metrics")
    save_file(
        {k: v.contiguous().cpu() for k, v in avg.state_dict().items()},
        str(out / (method + ".safetensors")),
        metadata={"method": method, "version": "2.6"},
    )
    (out / (method + ".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, default=Path("checkpoints/front_detail"))
    p.add_argument("--method", choices=["flow", "regression"], default="flow")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--seed", type=int, default=26)
    a = p.parse_args()
    if min(a.steps, a.batch) < 1:
        p.error("Steps and batch must be positive")
    train(a.data, a.out, a.method, a.steps, a.batch, a.seed)
