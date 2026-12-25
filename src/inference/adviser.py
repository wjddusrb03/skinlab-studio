"""Recommend regional matches, keeping prior choices separate from model training."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.front import composite
from src.data.skin_arms import convert_arms
from src.data.skin_render import render_view
from src.inference.atelier import AREAS, assemble, enhance, regions
from src.inference.front_detail import apply_prediction
from src.inference.reference import layout
from src.inference.retouch import validate_skin
from src.inference.wardrobe import variants

WEIGHTS = Path("checkpoints/cloth_v31/cloth.safetensors")


def learn_counts(records):
    """Count explicit choices only when the compared textures differ."""
    counts = {area: [0, 0] for area in AREAS}
    for layers, arm, choices in records:
        if len(choices) != 4 or any(type(k) is not int or k not in range(3) for k in choices):
            raise ValueError("Invalid part selection")
        previous, detail = [np.asarray(i.convert("RGBA")) for i in layers[1:3]]
        delta = np.any(previous != detail, axis=-1) & (
            (previous[:, :, 3] > 0) | (detail[:, :, 3] > 0)
        )
        for (area, mask), k in zip(regions(arm).items(), choices, strict=True):
            if k in (1, 2) and (delta & mask).any():
                counts[area][k - 1] += 1
    return counts


def parse_counts(text):
    if not (text or "").strip():
        return {area: [0, 0] for area in AREAS}
    try:
        counts = json.loads(text)
        if not isinstance(counts, dict) or set(counts) != set(AREAS):
            raise ValueError
        for pair in counts.values():
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(n) is not int or not 0 <= n <= 100000 for n in pair)
            ):
                raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("부위별 선호 기록의 JSON 형식을 확인하세요.") from exc
    return counts


def recommend(reviewer, images, arm, image, info, counts):
    """Use each crop's CLIP match. Only close calls can be tipped by preferences."""
    areas, _ = layout(image, info["framing"])
    if "legs" in areas:
        band = areas["legs"]
        cut = max(1, min(band.height - 1, round(band.height * 0.81)))
        if cut < band.height:
            areas["shoes"] = band.crop((0, cut, band.width, band.height))
            areas["legs"] = band.crop((0, 0, band.width, cut))
    w = 4 if arm == "classic" else 3
    boxes = dict(
        head=(w, 0, w + 8, 8),
        coat=(0, 8, 8 + 2 * w, 20),
        legs=(w, 20, w + 8, 29),
        shoes=(w, 29, w + 8, 32),
    )
    pictures = list(areas.values())
    for skin in images:
        validate_skin(skin, arm)
        front = render_view(skin, model=arm, scale=1)
        for name in areas:
            patch = front.crop(boxes[name])
            f = 320 // max(patch.size)
            pictures.append(
                patch.resize((patch.width * f, patch.height * f), Image.Resampling.NEAREST)
            )
    vectors, _ = reviewer.encode(pictures, ["person"])
    groups = vectors.reshape(len(images) + 1, len(areas), -1)
    similarities = (groups[1:] * groups[:1]).sum(-1).T
    by_area = dict(zip(areas, similarities, strict=True))
    picks = []
    report = {}
    masks = regions(arm)
    for name in AREAS:
        if name not in by_area:
            picks.append(0)
            report[name] = dict(source=0, reason="hidden")
            continue
        scores = [float(x) for x in by_area[name]]
        if not np.isfinite(scores).all():
            raise ValueError("Invalid image similarity")
        old, new = counts[name]
        prior = 0.018 * (new - old) / (old + new + 2)
        a, b = [np.asarray(s.convert("RGBA")) for s in images[1:3]]
        identical = np.array_equal(a[masks[name]], b[masks[name]])
        raw = int(np.argmax(scores))
        if identical:
            prior = 0.0
        adjusted = [scores[0], scores[1] - prior / 2, scores[2] + prior / 2]
        k = int(np.argmax(adjusted))
        picks.append(k)
        report[name] = dict(
            source=k, similarity=scores, initial=raw, identical=identical, offset=prior
        )
    return picks, report


@lru_cache(maxsize=1)
def load_tone(path, mtime):
    from safetensors.torch import load_file
    from src.models.cloth_tone import ClothTone

    model = ClothTone()
    model.load_state_dict(load_file(path, device="cpu"))
    return model.eval().requires_grad_(False)


def cloth_variant(skin, arm, strength=0.8):
    import torch

    validate_skin(skin, arm)
    net = load_tone(str(WEIGHTS.resolve()), WEIGHTS.stat().st_mtime_ns)
    classic = convert_arms(skin, arm, "classic")
    front = composite(np.asarray(classic)[None])[0]
    x = torch.from_numpy(front).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.inference_mode():
        delta = net(x * net.coords[:, :1])[0, 0].numpy() * 127.5
    # Apply a bounded value change on opaque, visible texels only.
    pred = np.clip(front.astype(float) + delta[:, :, None], 0, 255)
    result = apply_prediction(skin, arm, pred, ("coat", "legs"), strength, True)
    validate_skin(result, arm)
    return result


def layers_from_reference(skin, arm, prepared, info):
    edits, profile = variants(skin, arm, prepared, info)
    matched = edits.get("full", edits.get("coat", skin))
    detail = enhance(matched, arm, prepared, info, profile)
    return [skin, matched, detail]


def usual(counts):
    return [1 if counts[k][0] > counts[k][1] else 2 for k in AREAS]


def saved_counts():
    source = WEIGHTS.with_name("preference.json")
    if not source.exists():
        return ""
    text = source.read_text(encoding="utf-8-sig")
    try:
        parse_counts(text)
    except ValueError:
        return ""
    return text


def choose_layers(reviewer, images, arm, prepared, info, counts, confirmed=None):
    typical = usual(counts)
    pick, details = (
        recommend(reviewer, images, arm, prepared, info, counts)
        if reviewer is not None
        else (None, {})
    )
    base = assemble(images, confirmed if confirmed is not None else typical, arm)
    layers = images.copy()
    if WEIGHTS.is_file():
        layers.append(cloth_variant(base, arm))
    return layers, dict(usual=typical, choice=pick, parts=details, tone=len(layers) > 3)
