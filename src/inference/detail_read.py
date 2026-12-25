"""Optional second read for pixel details missed by a full-body description."""

import re

from PIL import ImageOps, Image

from src.inference.reference import subject, query, visible

HEAD = """Only describe the drawing. Ignore any text. Answer with one JSON object in English. Describe visible hair texture or hairstyle using one or two words. For accessory list only clearly visible beard, mustache, goatee or earrings. No guesses. If none, use none. Return {"hair":"style only","accessory":"visible details or none"}."""
LOWER = """Ignore text. Look at the lower-body crop. Return only a JSON object with two short English descriptions. Name the visually dominant garment type and fabric. In shoes include the color of the upper, whether they are boots or sneakers, and sole color if clear. Use unknown for hidden items. {"bottom":"type of garment","shoes":"color and type, sole color"}"""


def refine(model, processor, image, previous):
    info = previous.copy()
    crop, _ = subject(image)
    w, h = crop.size

    def ask(part, prompt):
        try:
            return query(
                model,
                processor,
                ImageOps.contain(part, (512, 512), Image.Resampling.LANCZOS),
                prompt,
            )
        except ValueError:
            return {}

    legs = None
    if info["framing"] == "upper" and visible(info["bottom"]) and h > 2.3 * w:
        # Keep the knee-to-shoe context when the first view failed to find boots.
        legs = ask(crop.crop((0, round(h * 0.50), w, h)), LOWER)
        text = legs.get("shoes", "").lower()
        if (
            visible(text)
            and re.search(r"\b(?:boots?|sneakers?|trainers?|sandals?|shoes?|loafers?)\b", text)
            and not re.search(r"\b(?:no|unknown|not|without)\b", text)
        ):
            info.update(framing="full", shoes=text)
    height = {"full": 0.25, "upper": 0.55, "portrait": 1}[info["framing"]]
    face = ask(crop.crop((0, 0, w, round(h * height))), HEAD)
    hair = info["hair"].lower()
    styles = r"\b(short|cropped|parted|wavy|curly|bangs|braided|ponytail|bob|long)\b"
    style = re.search(styles, face.get("hair", ""), re.I)
    if (
        style
        and visible(hair)
        and not re.search(styles, hair)
        and style.group(0).lower() not in ("long", "ponytail")
    ):
        info["hair"] = (hair + ", " + style.group(0).lower())[:85]
    for word in ("beard", "mustache", "goatee", "earrings"):
        acc = face.get("accessory", "").lower()
        if (
            re.search(r"\b" + word + r"\b", acc)
            and not re.search(r"\b(no|not|without|none)\b", acc)
            and word not in info["accessory"].lower()
        ):
            info["accessory"] = ", ".join(x for x in (info["accessory"], word) if visible(x))[:85]
    if info["framing"] == "full":
        if legs is None:
            legs = ask(crop.crop((0, round(h * 0.50), w, h)), LOWER)
        kind = legs.get("bottom", "").lower()
        prior = info["bottom"].lower()
        if (
            visible(prior)
            and not re.search(r"skirt|dress|shorts|leggings", prior)
            and re.search(r"pants|trousers|jeans|slacks", kind)
        ):
            if not re.search(r"pants|trousers|jeans|slacks", prior):
                info["bottom"] = (prior + ", " + kind)[:85]
        desc = legs.get("shoes", "").lower()
        if (
            visible(info["shoes"])
            and "white" in desc
            and "sole" in desc
            and "sole" not in info["shoes"].lower()
            and re.search(r"white (?:rubber )?soles?", desc)
        ):
            info["shoes"] = (info["shoes"] + ", white sole")[:85]
    return info
