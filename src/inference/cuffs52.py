"""Additional close and wide observations for the garment reader."""

from PIL import Image
from src.inference.reference import subject
from src.inference.review import square

PROMPTS = {
    "bow": (
        "a wide ribbon tied into a bow at the collar",
        "a bow tie on the chest",
        "a school uniform with a ribbon bow",
    ),
    "tie": ("a long narrow necktie", "a business suit and tie", "a shirt with a long pointed tie"),
    "plain": (
        "a plain neckline",
        "a collar with no neckwear",
        "a shirt with buttons down the middle",
    ),
    "wrap": ("a scarf wrapped around the neck", "a high collar", "a neckerchief"),
    "short": (
        "a short sleeve t-shirt",
        "a top with short sleeves and exposed elbows",
        "a shirt ending above the elbows",
    ),
    "bare": (
        "a sleeveless shirt",
        "a top with completely bare shoulders",
        "a sleeveless dress showing bare upper arms",
    ),
    "long": (
        "long sleeves reaching the wrists",
        "long sleeves that completely cover both arms",
        "a jacket with long sleeves",
    ),
    "rolled": (
        "a long sleeved shirt with rolled up sleeves",
        "long sleeves pushed up to the elbows",
        "a button down shirt with rolled cuffs",
    ),
    "gloves": (
        "long gloves and bare shoulders",
        "detached sleeves on bare arms",
        "arm warmers separate from the top",
    ),
}


def tiles(image, ev):
    if not ev.get("origin"):
        return {}, {}
    im, mask = subject(image)
    im = im.convert("RGBA")
    im.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    x, y = ev["origin"]
    w, h = ev["scale"]
    parts = {}
    boxes = {}
    for name, l, t, r, b in [
        ("collar", -0.26, -0.11, 0.26, 0.42),
        ("chest", -0.50, -0.18, 0.50, 0.60),
        ("outfit", -0.90, -0.12, 0.90, 1.30),
        ("left", -0.87, -0.07, -0.18, 1.02),
        ("right", 0.18, -0.07, 0.87, 1.02),
    ]:
        bounds = [
            max(0, int(x + l * w)),
            max(0, int(y + t * h)),
            min(im.width, int(x + r * w) + 1),
            min(im.height, int(y + b * h) + 1),
        ]
        if bounds[2] - bounds[0] < 5 or bounds[3] - bounds[1] < 5:
            return {}, {}
        boxes[name] = bounds
        parts[name] = im.crop(bounds)
    return parts, boxes


def observe(image, ev, reviewer):
    import torch

    parts, boxes = tiles(image, ev)
    if not parts:
        return {}
    captions = ["an anime character wearing " + p for group in PROMPTS.values() for p in group]
    tokens = reviewer.tokenizer(
        captions, padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to("cuda")
    inputs = reviewer.pre(images=[square(pic) for pic in parts.values()], return_tensors="pt").to(
        "cuda"
    )
    with torch.inference_mode():
        out = reviewer.model(**tokens, **inputs)
        cos = (out.image_embeds.float() @ out.text_embeds.float().T).cpu().numpy()
    scores = {
        key: {
            k: round(float(v), 6) for k, v in zip(PROMPTS, row.reshape(-1, 3).mean(1), strict=True)
        }
        for key, row in zip(parts, cos, strict=True)
    }
    return dict(boxes=boxes, scores=scores)
