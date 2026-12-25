"""Small additive LoRA trained on top of the frozen, merged pa_v4 U-Net."""

import hashlib
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_PATH = Path("checkpoints/paired_v27/paired.safetensors")
SUFFIXES = (".attn2.to_q", ".attn2.to_k", ".attn2.to_v", ".attn2.to_out.0")
FORMAT = "skin-paired-v1"


def fingerprint(base):
    with (Path(base) / "unet" / "adapter_model.safetensors").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def targets(unet):
    return {
        k: v for k, v in unet.named_modules() if k.endswith(SUFFIXES) and isinstance(v, nn.Linear)
    }


class LowRank(nn.Module):
    """Scale alpha/r is 1. Keep the trainable tensors in float32."""

    def __init__(self, linear, rank):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.down = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.up = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)).to(x.dtype)


def attach(unet, rank=8):
    layers = {}
    for name, layer in targets(unet).items():
        layers[name] = LowRank(layer, rank)
        unet.set_submodule(name, layers[name])
    if not layers:
        raise ValueError("No cross-attention targets")
    return layers


def save_adapter(layers, path, base_hash):
    data = {}
    for name, layer in layers.items():
        data[name + ".down"] = layer.down.weight.detach().cpu()
        data[name + ".up"] = layer.up.weight.detach().cpu()
    if not all(torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid adapter weights")
    save_file(data, str(path), metadata={"format": FORMAT, "base": base_hash})


@torch.no_grad()
def merge_adapter(unet, path, base_hash):
    """Validate the entire adapter before changing the in-memory U-Net."""
    layers = targets(unet)
    if getattr(unet, "_paired_applied", False) or not layers:
        raise ValueError("Expected a fresh pa_v4 U-Net")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        info = f.metadata() or {}
        if info.get("format") != FORMAT or info.get("base") != base_hash:
            raise ValueError("pa_v4 가중치와 v2.7 보정 파일이 일치하지 않습니다.")
        if set(f.keys()) != {k + s for k in layers for s in (".down", ".up")}:
            raise ValueError("Unexpected adapter layers")
        tensors = {}
        for k, layer in layers.items():
            down, up = f.get_tensor(k + ".down"), f.get_tensor(k + ".up")
            if (
                down.ndim != 2
                or not 1 <= len(down) <= 32
                or down.shape[1] != layer.in_features
                or up.shape != (layer.out_features, len(down))
                or not all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in (down, up))
            ):
                raise ValueError("Invalid adapter tensor")
            tensors[k] = (down, up)
        for k, layer in layers.items():
            down, up = tensors[k]
            weight = layer.weight
            delta = up.to(weight.device) @ down.to(weight.device)
            weight.copy_(weight.float() + delta)
    unet._paired_applied = True
