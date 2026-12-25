"""Generate and shortlist two faces, locking the rest of a selected 64px skin."""

from functools import lru_cache
import hashlib
from pathlib import Path
import re

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.details import block, rgb
from src.inference.reference import layout, visible, subject
from src.inference.retouch import validate_skin

WEIGHTS = Path("checkpoints/face_v33/face.safetensors")


@lru_cache(maxsize=1)
def _load(path, mtime):
    from safetensors.torch import load_file
    from src.models.face_diffusion import FaceDiffusion

    model = FaceDiffusion()
    model.load_state_dict(load_file(path, device="cpu"))
    return model.eval().requires_grad_(False)


def sample(base, allowed, seed, count=96):
    import torch
    from src.models.face_diffusion import complete

    model = _load(str(WEIGHTS.resolve()), WEIGHTS.stat().st_mtime_ns)
    x = torch.from_numpy(base.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    x = x.expand(count, -1, -1, -1)
    region = torch.from_numpy(allowed).float()[None, None].repeat(count, 1, 1, 1)
    # Vary how much of the bridge, eye whites and brow line are given as context.
    region[::2, :, 4:6, 3:5] = 0
    region[1::3, :, 5, [1, 6]] = 0
    region[2::4, :, 3, :] = 0
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    result = complete(model, x, region, noise, steps=16)
    return (result.permute(0, 2, 3, 1).numpy() + 1) * 127.5


def composite(atlas, p):
    under, over = [Image.fromarray(block(atlas, p, name)) for name in ("head", "hat")]
    return Image.alpha_composite(under, over).convert("RGB")


def head_crop(reference, frame):
    areas, (cut, _) = layout(reference, frame)
    if frame == "portrait":
        return areas["head"]
    image, mask = subject(reference)
    end = max(1, round(image.height * cut))
    xs = np.nonzero(mask[:end])[1]
    if len(xs) == 0:
        return areas["head"]
    # Include the lower jaw when the detected neck cuts through the mouth.
    margin = max(2, round(end * 0.05))
    return image.crop(
        (
            max(0, int(xs.min()) - margin),
            0,
            min(image.width, int(xs.max()) + 1 + margin),
            min(image.height, round(end * 1.26)),
        )
    )


def harmonize(z, skin, eye_name, original):
    # Preserve generated light/dark shapes while limiting hue shifts.
    iris = next(
        (
            np.array(c)
            for name, c in {
                "green": (54, 98, 76),
                "blue": (56, 98, 142),
                "gray": (89, 97, 111),
                "purple": (103, 63, 142),
                "black": (45, 36, 41),
                "brown": (91, 52, 37),
            }.items()
            if name in eye_name.lower()
        ),
        None,
    )
    light = z @ np.array([0.26, 0.61, 0.13])
    if iris is not None:
        tone = iris - iris.mean()
        for x in (2, 5):
            value = light[:, 4:6, x, None]
            tint = value + tone * np.clip(value / 64, 0, 1)
            z[:, 4:6, x] = np.where(value < 145, 0.09 * z[:, 4:6, x] + 0.91 * tint, z[:, 4:6, x])
    for x in (1, 6):
        eyes = z[:, 4:6, x]
        value = light[:, 4:6, x, None]
        eyes[:] = np.where(value > 165, value + [5, 1, -6], 0.39 * eyes + 0.61 * value)
    for y in (3, 4, 5, 6):
        for x in range(1, 7):
            if y in (4, 5) and x not in (3, 4):
                continue
            base = skin if y != 3 else original[y, x].astype(float)
            value = light[:, y, x, None]
            z[:, y, x] = 0.22 * z[:, y, x] + 0.78 * (
                base
                * np.clip(value / (base @ [0.26, 0.61, 0.13] + 1), 0.42 if y == 3 else 0.72, 1.13)
            )
    return np.clip(z, 0, 255)


def shortlist(pred, allowed, original, skin, specs, eye_name):
    """Use both eyes and visible skin, then keep different amounts of dark detail."""
    # Gently balance opposite eyes and harmonise skin tones. No eye templates are pasted.
    z = pred * 0.67 + pred[:, :, ::-1] * 0.33
    dist = np.linalg.norm(z - skin, axis=3)
    z = np.where((dist < 62)[..., None], 0.63 * z + 0.37 * skin, z)
    z = harmonize(z, skin, eye_name, original)
    z = np.where(allowed[None, :, :, None], z, original[None])
    value = z @ np.array([0.26, 0.61, 0.13])
    # Read out the paired eye sockets. In glasses the upper row is behind the rim.
    iris = value[:, 4:6, [2, 5]]
    edge = value[:, 4:6, [1, 6]]
    if specs:
        iris = iris[:, 1:]
        edge = edge[:, 1:]
    strength = (edge - iris).max(1).min(1)
    darkness = iris.min(1).max(1)
    cheeks = np.linalg.norm(z[:, 6, [2, 5]] - skin, axis=2).mean(1)
    bridge = np.linalg.norm(z[:, 4:6, 3:5] - skin, axis=3).mean((1, 2))
    asym = np.abs(iris[:, :, 0] - iris[:, :, 1]).mean(1)
    loss = (
        np.maximum(92 - strength, 0)
        + np.maximum(darkness - 92, 0) * 1.5
        + 0.35 * asym
        + 0.12 * cheeks
        + 0.5 * bridge
    )
    if specs:
        style = value[:, 5, [2, 5]].mean(1)
        targets = (40, 93)
    else:
        style = value[:, 4, [1, 2, 5, 6]].mean(1)
        targets = (skin.mean(), 57)
    # Reject nearly duplicate images and discourage highly asymmetric brows.
    diff = np.abs(z - original)[..., allowed, :].mean((1, 2))
    loss += np.maximum(17 - diff, 0) * 1.3
    if not specs:
        loss += np.maximum(94 - (edge[:, 1] - iris[:, 1]).min(1), 0) * 0.78
    images = np.rint(np.clip(z, 0, 255)).astype("uint8")
    groups = []
    used = set()
    for target in targets:
        penalty = loss + 0.85 * np.abs(style - target)
        group = []
        for idx in np.argsort(penalty, kind="stable"):
            if int(idx) in used:
                continue
            if any(np.abs(z[idx] - z[j])[allowed].mean() < 8 for j, _ in group):
                continue
            group.append((int(idx), float(penalty[idx])))
            used.add(int(idx))
            if len(group) == 7:
                break
        groups.append(group)
    return images, groups


def face_options(skin, arm, info, colors, reference, reviewer=None):
    hair = info.get("hair", "")
    if (
        not WEIGHTS.is_file()
        or not visible(hair)
        or "face" not in colors
        or re.search("mask|helmet|hood|bald", hair + " " + info.get("headwear", ""), re.I)
    ):
        return [], {}
    validate_skin(skin, arm)
    p = get_body_parts(arm)
    atlas = np.array(skin.convert("RGBA"))
    head = block(atlas, p, "head")[:, :, :3]
    hat = block(atlas, p, "hat")
    allowed = np.zeros((8, 8), dtype=bool)
    allowed[3:7, 1:7] = True
    allowed &= hat[:, :, 3] == 0
    text = (info.get("accessory", "") + " " + info.get("headwear", "")).lower()
    specs = bool(re.search("glasses|spectacles", text))
    if re.search("beard|goatee|moustache|mustache", text):
        allowed[6] = False
    # Keep a visible lip accent and any facial hair from the approved design.
    if head[6, 3].mean() < 0.83 * np.mean(rgb(colors["face"])):
        allowed[6, 3:5] = False
    if allowed.sum() < 5:
        return [], {}
    seed = int.from_bytes(hashlib.sha256(head.tobytes()).digest()[:4], "little")
    surface = np.array(composite(atlas, p))
    if specs:
        surface[4:7] = head[4:7]
    candidates, groups = shortlist(
        sample(surface, allowed, seed),
        allowed,
        head,
        np.array(rgb(colors["face"])),
        specs,
        info.get("eyes", ""),
    )
    if not all(groups):
        return [], {}
    options = {}
    for group in groups:
        for idx, _ in group:
            a = atlas.copy()
            block(a, p, "head")[:, :, :3][allowed] = candidates[idx][allowed]
            options[idx] = a
    similarity = {}
    if reviewer is not None:
        pictures = [head_crop(reference, info["framing"])]
        for item in [atlas, *options.values()]:
            pictures.append(composite(item, p).resize((320, 320), Image.Resampling.NEAREST))
        vec, _ = reviewer.encode(pictures, ["person"])
        similarity = dict(zip([-1, *options], (vec[1:] @ vec[0]).tolist(), strict=True))
        if not np.isfinite(list(similarity.values())).all():
            raise ValueError("Invalid face score")
    report = dict(
        seed=seed,
        samples=len(candidates),
        editable=int(allowed.sum()),
        base=similarity.get(-1),
        selected=[],
    )
    results = []
    for group in groups:

        def merit(item):
            idx, penalty = item
            score = similarity.get(idx, 0) - penalty * 0.0006
            if results:
                delta = np.abs(options[idx].astype(float) - np.asarray(results[0])).sum() / (
                    3 * allowed.sum()
                )
                score -= max(0, 29 - delta) * 0.003
            return score

        idx, penalty = max(group, key=merit)
        result = Image.fromarray(options[idx])
        validate_skin(result, arm)
        results.append(result)
        report["selected"].append(
            dict(
                index=idx,
                face_clip=similarity.get(idx),
                penalty=penalty,
                changed=int(np.any(atlas != options[idx], axis=2).sum()),
            )
        )
    return results, report
