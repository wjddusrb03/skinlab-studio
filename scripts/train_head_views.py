"""Train on the checked group split, omitting front duplicates across partitions."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from src.models.head_views import HeadViews, VIEWS, constant_hair
from src.data.skin_format import get_body_parts


def read_views(folder, device):
    parts = get_body_parts()
    records = [
        json.loads(s) for s in (folder / "parts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    with np.load(folder / "parts.npz", allow_pickle=False) as data:
        front = data["head"]
    if len(records) != len(front) or len({r["group"] for r in records}) != len(front):
        raise ValueError("Invalid source groups")
    source = np.memmap(folder / "atlases.rgba", mode="r", dtype=np.uint8).reshape(-1, 64, 64, 4)
    ids = np.asarray([r["source_index"] for r in records], dtype=int)
    if ids.min() < 0 or ids.max() >= len(source):
        raise ValueError("Invalid index")

    def surface(view):
        def pixels(name):
            x, y, u, v = parts[name].faces()[view]
            return source[ids, y:v, x:u].astype(np.float32)

        a, b = pixels("head"), pixels("hat")
        alpha = b[:, :, :, 3:] / 255
        return np.rint(a[:, :, :, :3] * (1 - alpha) + b[:, :, :, :3] * alpha).astype(np.uint8)

    if not np.array_equal(surface("front"), front):
        raise ValueError("Atlas order changed")
    # Keep just one sample even if a face is reused on another costume.
    seen = set()
    split = {k: [] for k in ("train", "valid", "test")}
    for i, (r, x) in enumerate(zip(records, front, strict=True)):
        key = min(x.tobytes(), x[:, ::-1].tobytes())
        if key in seen:
            continue
        seen.add(key)
        split[r["split"]].append(i)
    stack = np.stack([front] + [surface(v) for v in VIEWS], axis=1)
    return {
        k: torch.from_numpy(stack[ix]).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        for k, ix in split.items()
    }


@torch.inference_mode()
def evaluate(net, data):
    errors = [[], []]
    for batch in data.split(192):
        front, target = batch[:, 0], batch[:, 1:]
        for dst, output in zip(
            errors, (constant_hair(front)[:, None], net(front).clamp(-1, 1)), strict=True
        ):
            dst.append((output - target).abs().mean((2, 3, 4)) * 127.5)
    report = dict(n=len(data))
    for name, items in zip(("flat", "network"), errors, strict=True):
        values = torch.cat(items)
        report[name] = dict(zip(VIEWS, values.mean(0).tolist(), strict=True))
        report[name]["mae"] = values.mean().item()
    return report


def train(folder, out, steps=4000):
    torch.manual_seed(32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = read_views(folder, device)
    print({k: len(v) for k, v in splits.items()}, flush=True)
    data = splits["train"]
    out.mkdir(parents=True, exist_ok=False)
    model = HeadViews().to(device, memory_format=torch.channels_last)
    avg = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00008)
    for i in range(1, steps + 1):
        batch = data[torch.randint(len(data), (160,), device=device)]
        if i % 2:
            batch = batch[:, [0, 3, 2, 1, 4]].flip(-1)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(batch[:, 0])
            loss = F.smooth_l1_loss(pred, batch[:, 1:], beta=0.07)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(avg.parameters()), list(model.parameters()), max(1 / i, 0.015)
            )
        if i % 800 == 0:
            print(i, loss.item(), flush=True)
    report = dict(
        version="3.2",
        seed=32,
        steps=steps,
        batch=160,
        train=len(data),
        params=sum(p.numel() for p in model.parameters()),
        valid=evaluate(avg, splits["valid"]),
        test=evaluate(avg, splits["test"]),
    )
    if not np.isfinite(report["test"]["network"]["mae"]):
        raise ValueError("Training diverged")
    print(report, flush=True)
    save_file(
        {k: t.contiguous().cpu() for k, t in avg.state_dict().items()},
        str(out / "head.safetensors"),
        metadata={"version": "3.2"},
    )
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    train(args.folder, args.out)
