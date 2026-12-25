"""Independent hand, arm, neckline and silhouette observations from the same image."""

from PIL import Image
from src.inference.reference import subject
from src.inference.review import square

PROMPTS = {
    "dark": ("black gloves", "hands covered with dark leather gloves", "black gloved fingers"),
    "white": ("white gloves", "hands wearing bright white cotton gloves", "white gloved fingers"),
    "skin": ("bare hands", "exposed fingers and bare wrists", "hands with natural skin color"),
    "hidden": ("both hands hidden behind the back", "hands in pockets", "no visible hands"),
    "tank": (
        "a sleeveless top",
        "bare shoulders and exposed upper arms",
        "a tank top with shoulder straps",
    ),
    "cap": (
        "a T-shirt with short sleeves",
        "a short sleeve shirt",
        "covered shoulders and bare forearms",
    ),
    "shirt": (
        "a long sleeved shirt",
        "long sleeves reaching the wrists",
        "completely covered arms",
    ),
    "fold": (
        "sleeves rolled up to the elbows",
        "folded up shirt cuffs revealing the forearms",
        "rolled up long sleeves",
    ),
    "ribbon": (
        "a neck ribbon tied in a bow",
        "a school uniform ribbon bow",
        "a wide bow tie with two loops",
    ),
    "sailor": (
        "a sailor collar with a tied neckerchief",
        "a sailor uniform with a single scarf knot",
        "a sailor scarf hanging from a V shaped collar",
    ),
    "tie": ("a long necktie", "a narrow tie on a shirt", "a business tie"),
    "plain": ("a plain shirt collar", "an open neck and no tie", "a plain neckline"),
    "pony": (
        "a long high ponytail",
        "hair tied in a single ponytail",
        "hair pulled back into a long ponytail",
    ),
    "bun": (
        "hair tied up into a high bun",
        "a top knot hairstyle",
        "a round hair bun on top of the head",
    ),
    "loose": ("long hair down", "long flowing hair on both sides", "long loose hair"),
    "short": ("short hair", "a short haircut", "short cropped hair"),
}


def tiles(image, ev):
    if not ev.get("origin") or min(ev.get("scale", [0])) < 16:
        return {}, {}
    art, mask = subject(image)
    art = art.convert("RGBA")
    art.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    x, y = ev["origin"]
    w, h = ev["scale"]
    boxes = {}
    crops = {}
    for key, left, t, r, b in [
        ("left", -1.12, 0.48, -0.20, 1.58),
        ("right", 0.20, 0.48, 1.12, 1.58),
        ("hands", -1.10, 0.32, 1.10, 1.52),
        ("shoulders", -0.85, -0.12, 0.85, 0.53),
        ("arms", -1.05, -0.05, 1.05, 1.12),
        ("neck", -0.39, -0.10, 0.39, 0.55),
        ("head", -0.98, -y / h, 0.98, 0.44),
    ]:
        box = [
            max(0, int(x + left * w)),
            max(0, int(y + t * h)),
            min(art.width, int(x + r * w) + 1),
            min(art.height, int(y + b * h) + 1),
        ]
        if min(box[2] - box[0], box[3] - box[1]) < 8:
            continue
        part = art.crop(box)
        if part.getbbox():
            boxes[key] = box
            crops[key] = square(part)
    return crops, boxes


def observe(image, ev, reviewer):
    import torch

    crops, boxes = tiles(image, ev)
    if not crops:
        return {}
    captions = [
        "an anime illustration of a person with " + p for group in PROMPTS.values() for p in group
    ]
    tokens = reviewer.tokenizer(
        captions, padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to("cuda")
    views = reviewer.pre(images=list(crops.values()), return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = reviewer.model(**tokens, **views)
        scores = (out.image_embeds.float() @ out.text_embeds.float().T).cpu().numpy()
    return dict(
        boxes=boxes,
        scores={
            k: {
                label: round(float(v), 6)
                for label, v in zip(PROMPTS, row.reshape(-1, 3).mean(1), strict=True)
            }
            for k, row in zip(crops, scores, strict=True)
        },
    )
