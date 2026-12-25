"""Offline Gepo 100k inference. Adapted from Lopleec (MIT, see NOTICE).

Use our existing UV maps and run both classifier-free guidance branches in a
single forward pass. The bundle contains tensors and BPE files only.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_format import BASE_PARTS, get_body_parts, uv_masks


def geometry(model):
    valid, base = uv_masks(model)
    parts = get_body_parts(model)
    planes = np.zeros((10, 64, 64), dtype=np.float32)
    planes[0] = np.linspace(-1, 1, 64)
    planes[1] = planes[0].T
    for channel, (part, shell) in enumerate(
        zip(
            BASE_PARTS,
            ("hat", "jacket", "right_sleeve", "left_sleeve", "right_pants", "left_pants"),
            strict=True,
        ),
        start=2,
    ):
        for name in (part, shell):
            for x, y, end_x, end_y in parts[name].faces().values():
                planes[channel, y:end_y, x:end_x] = 1
    planes[8] = base
    planes[9] = valid & ~base
    return planes


def load_gepo(root):
    root = Path(root)
    if not (root / "gepo.safetensors").is_file():
        if not (root / "training_config.yaml").is_file():
            raise FileNotFoundError(f"Gepo bundle missing at {root}. Run scripts.prepare_gepo.")
        from mcskin_diffusion.inference import SkinDiffusionPipeline

        return SkinDiffusionPipeline(root)
    return Gepo(root)


class Gepo:
    def __init__(self, root):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Gepo requires CUDA")
        spec = importlib.util.find_spec("xformers")
        if spec is not None and spec.origin is None and "xformers" not in sys.modules:
            sys.modules["xformers"] = None
        from diffusers import UNet2DConditionModel
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
        from safetensors.torch import load_file

        self.tokenizer = CLIPTokenizer.from_pretrained(str(root), local_files_only=True)
        config = CLIPTextConfig(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            projection_dim=768,
            hidden_act="quick_gelu",
        )
        encoder = CLIPTextModel(config)
        weights = load_file(root / "text.safetensors")
        if "embeddings.token_embedding.weight" in encoder.state_dict():
            weights = {k.removeprefix("text_model."): v for k, v in weights.items()}
        encoder.load_state_dict(weights, strict=True)
        del weights
        if len(self.tokenizer) != 49408:
            raise ValueError("CLIP vocabulary missing")
        self.encoder = encoder.eval().to("cuda", dtype=torch.bfloat16)
        model = UNet2DConditionModel(
            sample_size=64,
            in_channels=14,
            out_channels=4,
            num_class_embeds=2,
            block_out_channels=(224, 320, 448, 640),
            layers_per_block=2,
            cross_attention_dim=768,
            down_block_types=("DownBlock2D",) + ("CrossAttnDownBlock2D",) * 3,
            up_block_types=("CrossAttnUpBlock2D",) * 3 + ("UpBlock2D",),
            attention_head_dim=8,
            norm_num_groups=32,
            time_embedding_type="fourier",
            time_embedding_dim=896,
            mid_block_type="UNetMidBlock2DCrossAttn",
        )
        model.load_state_dict(load_file(root / "gepo.safetensors"), strict=True)
        self.unet = model.eval().to("cuda", dtype=torch.bfloat16)

    def sample(self, prompt, model_type, seed, steps=40, guidance_scale=5.0):
        import torch

        if not prompt.strip() or model_type not in ("alex", "steve") or not 2 <= steps <= 100:
            raise ValueError("Check prompt, arm model and step count")
        model = "slim" if model_type == "alex" else "classic"
        label = int(model_type == "steve")
        prefix = f"Minecraft skin, {model_type} model, "
        text = prompt.strip()
        if text.lower().startswith("minecraft skin,"):
            text = text.split(",", 1)[1].strip()
        if text.lower().startswith(("steve model,", "alex model,")):
            if not text.lower().startswith(model_type):
                raise ValueError("Prompt arm style conflicts with model")
            text = text.split(",", 1)[1].strip()
        formatted = prefix + text
        ids = self.tokenizer(
            ["", formatted],
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            encoded = self.encoder(
                input_ids=ids.input_ids, attention_mask=ids.attention_mask
            ).last_hidden_state
            uv = torch.as_tensor(geometry(model), device="cuda")
            uv[0] = torch.linspace(-1, 1, 64, device="cuda")
            uv[1] = uv[0].T
            labels = torch.full((2,), label, dtype=torch.long, device="cuda")
            sigmas = (
                80 ** (1 / 7)
                + torch.linspace(0, 1, steps, device="cuda") * (0.002 ** (1 / 7) - 80 ** (1 / 7))
            ) ** 7
            rng = torch.Generator(device="cuda").manual_seed(seed)
            sample = torch.randn((1, 4, 64, 64), generator=rng, device="cuda") * sigmas[0]

            def denoise(x, sigma):
                denom = sigma.square() + 0.25
                inp = torch.cat((x * denom.rsqrt(), uv[None]), dim=1).expand(2, -1, -1, -1)
                pred = self.unet(
                    inp,
                    (sigma.log() * 0.25).expand(2),
                    encoder_hidden_states=encoded,
                    encoder_attention_mask=ids.attention_mask,
                    class_labels=labels,
                ).sample
                uncond, cond = (0.25 / denom * x + (0.5 * sigma / denom.sqrt()) * pred).chunk(2)
                return uncond + guidance_scale * (cond - uncond)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(steps - 1):
                    s, t = sigmas[i], sigmas[i + 1]
                    slope = (sample - denoise(sample, s)) / s
                    trial = sample + (t - s) * slope
                    correction = (trial - denoise(trial, t)) / t
                    sample = sample + (t - s) * (slope + correction) * 0.5
                sample = denoise(sample, sigmas[-1])
            if not torch.isfinite(sample).all():
                raise ValueError("Non-finite Gepo result")
            pixels = (
                ((sample[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
            )
        raw = Image.fromarray(pixels.copy())
        valid, base = uv_masks(model)
        pixels[~valid] = 0
        pixels[base, 3] = 255
        pixels[pixels[..., 3] == 0] = 0
        return (
            raw,
            Image.fromarray(pixels),
            dict(
                prompt=prompt,
                formatted_prompt=formatted,
                seed=seed,
                model_type=model_type,
                steps=steps,
                guidance_scale=guidance_scale,
            ),
        )
