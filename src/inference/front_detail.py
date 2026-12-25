"""Optional learned detail variations. Only front-facing RGB samples can change."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.front import FRONT, composite
from src.data.skin_arms import convert_arms
from src.data.skin_format import get_body_parts
from src.inference.retouch import validate_skin

WEIGHTS = Path("checkpoints/front_detail")
METHODS = ("regression", "flow")
REGIONS = ("head", "coat", "legs")


def available():
    return [k for k in METHODS if (WEIGHTS / (k + ".safetensors")).is_file()]


@lru_cache(maxsize=2)
def load_model(method, mtime):
    from safetensors.torch import load_file
    from src.models.front_detail import FrontDetail

    if method not in METHODS:
        raise ValueError("Unknown detail model")
    net = FrontDetail()
    net.load_state_dict(load_file(str(WEIGHTS / (method + ".safetensors")), device="cpu"))
    return net.eval().requires_grad_(False)


def predict(front, method, seed):
    import torch
    from src.models.front_detail import generate, coarsen

    if method not in available():
        raise FileNotFoundError("정면 보정 가중치가 없습니다. v2.6 설치 안내를 확인하세요.")
    path = WEIGHTS / (method + ".safetensors")
    net = load_model(method, path.stat().st_mtime_ns)
    x = torch.from_numpy(front).permute(2, 0, 1).float()[None] / 127.5 - 1
    pred = generate(net, coarsen(x * net.mask), method, seed)
    return (pred[0].permute(1, 2, 0).numpy() + 1) * 127.5


def apply_prediction(skin, arm, pred, regions, strength, protect_eyes):
    if not regions or not set(regions).issubset(REGIONS) or not 0 <= strength <= 1:
        raise ValueError("보정할 영역과 강도를 확인하세요.")
    if pred.shape != (32, 16, 3) or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    validate_skin(skin, arm)
    arr = np.array(skin.convert("RGBA"))
    parts = get_body_parts(arm)
    for name, layer, x, y in FRONT:
        region = "head" if y == 0 else "coat" if y == 8 else "legs"
        if region not in regions:
            continue

        def block(key):
            left, t, r, b = parts[key].front
            return arr[t:b, left:r]

        base, over = block(name), block(layer)
        h, w = base.shape[:2]
        dest = pred[y : y + h, x : x + (4 if w == 3 else w)]
        if w == 3:
            dest = dest[:, [0, 2, 3]]
        # Keep transparent, translucent and hidden texels intact.
        for tile, mask in ((base, over[:, :, 3] == 0), (over, over[:, :, 3] == 255)):
            if protect_eyes and region == "head":
                mask[3:7] = False
            rgb = tile[:, :, :3]
            result = np.rint(rgb * (1 - strength) + dest * strength)
            rgb[mask] = np.clip(result[mask], 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def refine(
    skin,
    arm="classic",
    *,
    method="regression",
    seed=42,
    regions=REGIONS,
    strength=0.60,
    protect_eyes=True,
):
    validate_skin(skin, arm)
    atlas = convert_arms(skin, arm, "classic")
    front = composite(np.asarray(atlas)[None])[0]
    pred = predict(front, method, seed)
    return apply_prediction(skin, arm, pred, regions, strength, protect_eyes)
