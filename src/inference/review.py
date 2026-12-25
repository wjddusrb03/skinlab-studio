"""Rank Blender front/back renders, with separate, auditable texture diagnostics."""

from pathlib import Path
import re

import numpy as np
from PIL import Image

from src.data.skin_render import render_view

# Two front views' worth of weight, one rear. Cosines are not probabilities.
VIEW_WEIGHTS = (2 / 3, 1 / 3)
REF_WEIGHT = 0.35


def square(image):
    im = image.convert("RGBA")
    im.thumbnail((480, 480), Image.Resampling.LANCZOS)
    side = max(im.size)
    out = Image.new("RGB", (side, side), "#e4e9ea")
    out.paste(im, ((side - im.width) // 2, (side - im.height) // 2), im)
    return out


def inspect_pixels(skin, arm):
    """Count adjacent pairs with a visible RGB step on the composite front."""
    view = np.asarray(render_view(skin, model=arm, scale=1), dtype=np.int16)[:, :, :3]
    x = (view.shape[1] - 8) // 2
    areas = {"face": view[:8, x : x + 8], "coat": view[8:20], "legs": view[20:, x : x + 8]}
    result = {}
    for area, arr in areas.items():
        contrast = np.concatenate([np.abs(np.diff(arr, axis=i)).max(-1).ravel() for i in (0, 1)])
        result[area] = round(float((contrast >= 32).mean()), 4)
    return result


def suggest_region(skin, arm, prompt):
    """Choose one visibly flat area and avoid likely intentional face coverings."""
    edges = inspect_pixels(skin, arm)
    protected = bool(
        re.search(
            r"\b(?:helmets?|masks?|masked|visor|faceless|blindfold|balaclava|astronaut|ninja|mummy|robot)\b",
            prompt,
            re.IGNORECASE,
        )
    )
    if edges["face"] < 0.04 and not protected:
        return "face"
    for key in ("coat", "legs"):
        if edges[key] < 0.04:
            return key
    return None


def face_imbalance(skin, arm):
    """Mean channel difference between mirrored pixels in rows 4–7 of the face."""
    rgb = np.asarray(render_view(skin, model=arm, scale=1), dtype=np.int16)[:, :, :3]
    x = (rgb.shape[1] - 8) // 2
    band = rgb[3:7, x : x + 8]
    return round(float(np.abs(band - band[:, ::-1]).mean()), 2)


def decision(rows, region=None, protect_simple=True, prefer_balance=True):
    """Keep original on a close call or when the target loses visible detail."""

    def weak(row):
        return {k for k, v in row["edges"].items() if v < 0.04}

    order = sorted(range(len(rows)), key=lambda i: -rows[i]["score"])
    if region is None:
        if protect_simple and any(not weak(row) for row in rows):
            order.sort(key=lambda i: bool(weak(rows[i])))
        return order
    area = "face" if region == "head" else region

    def accept(i):
        if i == 0 or not rows[i]["changed"]:
            return False
        gain = rows[i]["score"] - rows[0]["score"]
        if protect_simple:
            if area in weak(rows[i]):
                return False
            if area in weak(rows[0]) and gain >= -0.005:
                return True
        return gain >= 0.005

    eligible = [i for i in order if accept(i)]
    winner = eligible[0] if eligible else 0
    if eligible and prefer_balance and region in ("face", "head"):
        near = [i for i in eligible if rows[winner]["score"] - rows[i]["score"] <= 0.01]
        winner = min(near, key=lambda i: rows[i]["imbalance"])
    return [winner] + [i for i in order if i != winner]


class Reviewer:
    def __init__(
        self,
        weights=Path("checkpoints/reviewer/clip.safetensors"),
        tokenizer=Path("checkpoints/reviewer"),
    ):
        import torch
        from safetensors.torch import load_file
        from transformers import CLIPConfig, CLIPModel, CLIPTokenizer, CLIPImageProcessor

        if not Path(weights).is_file():
            raise FileNotFoundError("CLIP 파일이 없습니다. python -m scripts.setup_studio --full")
        self.tokenizer = CLIPTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
        if len(self.tokenizer) != 49408:
            raise ValueError("CLIP vocabulary missing")
        self.pre = CLIPImageProcessor()
        text = dict(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            projection_dim=768,
            hidden_act="quick_gelu",
        )
        vision = dict(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            patch_size=14,
            projection_dim=768,
            hidden_act="quick_gelu",
        )
        cfg = CLIPConfig(text_config=text, vision_config=vision, projection_dim=768)
        model = CLIPModel(cfg)
        state = load_file(str(weights))
        model.load_state_dict(
            {k: v for k, v in state.items() if not k.endswith(".position_ids")}, strict=True
        )
        self.model = model.eval().to("cuda", dtype=torch.float16)

    def encode(self, images, prompts):
        import torch

        tokens = self.tokenizer(
            ["a Minecraft skin of " + p.strip() for p in prompts],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to("cuda")
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(images), 20):
                inp = self.pre(
                    images=[square(im) for im in images[i : i + 20]], return_tensors="pt"
                ).to("cuda")
                out = self.model(**tokens, **inp)
                vectors.append(out.image_embeds.float().cpu().numpy())
        return np.concatenate(vectors), out.text_embeds.float().cpu().numpy()

    def score(self, pairs, prompt, reference=None):
        images = [im for pair in pairs for im in pair]
        if reference is not None:
            images.append(reference)
        vec, text = self.encode(images, [prompt])
        views = vec[: len(pairs) * 2].reshape(len(pairs), 2, -1)
        result = []
        for pair in views:
            sims = pair @ text[0]
            match = float(sims @ VIEW_WEIGHTS)
            ref = None
            score = match
            if reference is not None:
                ref = float((pair @ vec[-1]) @ VIEW_WEIGHTS)
                score = match * (1 - REF_WEIGHT) + ref * REF_WEIGHT
            result.append(
                dict(
                    front=float(sims[0]),
                    back=float(sims[1]),
                    text=match,
                    reference=ref,
                    score=score,
                )
            )
        return result
