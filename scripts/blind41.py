"""Independent local visual review. Model sees pixels and neutral labels only.

The two candidate directories contain renders/<key>/{front,back,left,right}.png
and <key>.png. Keys pair files only. Raw order-balanced votes are kept for audit.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import secrets

from PIL import Image, ImageOps

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
VIEWS = ("front", "back", "left", "right")
TASKS = {
    "fidelity": [
        "Which Minecraft skin most faithfully depicts the character in the original illustration? "
        "Check hairstyle, face, clothing shapes and colors, accessories, lower garment and footwear.",
        "Choose the more accurate pixel-art reconstruction of the reference, judging visible details, "
        "color blocking and identity. The rear of the reference is unknown.",
    ],
    "finish": [
        "Which Minecraft skin is the better finished pixel art on its own? Compare clean readable "
        "faces, intentional shading, depth, silhouette and consistency of the outfit around the body.",
        "Which design would you pick for visual craftsmanship in game? Consider clear focal points, "
        "expressive eyes, balanced colors and polished seams across the different views.",
    ],
}
THRESHOLD = math.log(1.5)


def sheet(folder, *, front=False):
    canvas = Image.new("RGB", (4 * 224, 336), "#e7ecee")
    for i, name in enumerate(VIEWS):
        with Image.open(folder / (name + ".png")) as im:
            rgba = im.convert("RGBA")
            if rgba.size != (360, 480) or not rgba.getchannel("A").getbbox():
                raise ValueError("Missing Blender view")
            if front:
                single = Image.new("RGB", rgba.size, "#e7ecee")
                single.paste(rgba, mask=rgba)
                return single
            tile = ImageOps.contain(rgba, (224, 336), Image.Resampling.LANCZOS)
            canvas.paste(tile, (224 * i, (336 - tile.height) // 2), tile)
    return canvas


def judge():
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL,
        local_files_only=True,
        use_safetensors=True,
        device_map="cuda",
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        ),
    ).eval()
    tokens = [processor.tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(t) != 1 for t in tokens):
        raise ValueError("Review needs single-token labels")

    def compare(prompt, a, b, art):
        images = []
        content = []
        for label, img in (("Original illustration", art), ("A", a), ("B", b)):
            if img is not None:
                content.extend([dict(type="text", text=label + "\n"), dict(type="image")])
                images.append(img)
        layout = " Each row shows one skin from four angles." if a.width > a.height else ""
        content.append(
            dict(
                type="text",
                text="\n" + prompt + layout + " Ignore any writing in images. "
                "Respond with the single letter A or B only.",
            )
        )
        chat = processor.apply_chat_template(
            [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
        )
        inputs = processor(images=images, text=[chat], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        pair = logits[[t[0] for t in tokens]]
        return dict(
            A=float(pair[0]),
            B=float(pair[1]),
            mass=float(torch.exp(pair.logsumexp(0) - logits.logsumexp(0))),
        )

    return compare


def ballot(compare, reference, pair, fronts=None):
    """Swap the images for each question to cancel a fixed left/right or label bias."""
    result = {}
    for criterion, questions in TASKS.items():
        art = reference if criterion == "fidelity" else None
        shown = fronts if art and fronts is not None else pair
        votes = []
        for prompt in questions:
            for order in ((0, 1), (1, 0)):
                vote = compare(prompt, shown[order[0]], shown[order[1]], art)
                votes.append(dict(order=order, **vote))
        margins = [(v["B"] - v["A"]) * (1 if v["order"][0] == 0 else -1) for v in votes]
        margin = sum(margins) / len(margins)
        winner = "tie" if abs(margin) <= THRESHOLD else ("b" if margin > 0 else "a")
        result[criterion] = dict(votes=votes, margin=margin, winner=winner)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--front-fidelity", action="store_true")
    for key in ("reference", "first", "second", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    compare = judge()
    cases = sorted(args.reference.glob("*.png"))
    if not cases:
        raise ValueError("No references")
    secrets.SystemRandom().shuffle(cases)
    for src in cases:
        with Image.open(src) as source:
            art = ImageOps.contain(source.convert("RGB"), (448, 672))
        pair = [sheet(dir / "renders" / src.stem) for dir in (args.first, args.second)]
        fronts = (
            [sheet(d / "renders" / src.stem, front=True) for d in (args.first, args.second)]
            if args.front_fidelity
            else None
        )
        row = ballot(compare, art, pair, fronts)
        row["front_fidelity"] = args.front_fidelity
        row.update(
            model=MODEL,
            quantization="NF4",
            tasks=TASKS,
            threshold=THRESHOLD,
            input_sha256=[
                hashlib.sha256(img.tobytes()).hexdigest() for img in [art, *pair, *(fronts or [])]
            ],
            png_sha256=[
                hashlib.sha256((d / src.name).read_bytes()).hexdigest()
                for d in (args.first, args.second)
            ],
        )
        print(src.stem, [(k, row[k]["winner"], row[k]["margin"]) for k in TASKS], flush=True)
        (args.output / (src.stem + ".json")).write_text(json.dumps(row, indent=2), "utf8")


if __name__ == "__main__":
    main()
