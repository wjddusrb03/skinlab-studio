"""Turn local character observations and measured colours into editable Classic designs."""

from __future__ import annotations

import re

import numpy as np

from src.inference.attribute_read import FACIAL_HAIR, fingerprint
from src.inference.reference import analyze, layout, prepare, subject, visible
from src.inference.wardrobe import extract, hint, sample, to_hex


def _distance(a, b):
    return np.linalg.norm(np.subtract(a, b), axis=-1)


def _palette(image, info, garment):
    """Refine conflicting swatches inside the silhouette, away from seams and hems."""
    colors = extract(image, info)
    if info["framing"] != "full":
        return colors
    picture, mask = subject(image)
    pixels = np.asarray(picture, dtype=float)
    h, w = mask.shape
    y, x = np.indices(mask.shape)
    y = y / h
    x = x / w
    _, waist = layout(image, "full")[1]

    def pick(key, area, anchor=None):
        colors[key] = sample(pixels[area & mask], colors[key], anchor)

    # A contrast sleeve can be much paler than the centre panels. Exclude the undershirt.
    panels = (y > 0.206) & (y < min(0.41, waist - 0.015)) & (abs(x - 0.5) > 0.13)
    panels &= abs(x - 0.5) < 0.239
    pick("top", panels)
    pick("inner", (y > 0.225) & (y < min(0.405, waist)) & (abs(x - 0.5) < 0.052))
    if "coat" in info["top"].lower() or garment.get("top") == "coat":
        pick("bottom", (y > 0.67) & (y < 0.845) & (abs(x - 0.5) < 0.27))
    shoes = info["shoes"].lower()
    upper = (y > 0.953) & (y < 0.987)
    if re.search(r"red|pink|burgundy|blue|green|yellow|orange|purple", shoes):
        vivid = upper & mask & (np.ptp(pixels, axis=2) > 40)
        if vivid.sum() > 0.05 * (mask & upper).sum():
            pick("shoes", vivid)
    if "scarf" in info["accessory"].lower() or garment.get("neck") == "scarf":
        colors.setdefault("scarf", colors["inner"])
        pick("scarf", (y > 0.125) & (y < 0.191) & (abs(x - 0.5) < 0.17), hint(info["accessory"]))
        # Coordinates refer to the viewer. Use the hanging portion, below the collar.
        tail = mask & (y > 0.21) & (y < 0.45) & (_distance(pixels, colors["scarf"]) < 42)
        colors["tail"] = "left" if (tail & (x < 0.5)).sum() > (tail & (x >= 0.5)).sum() else "right"
    return colors


def _haircut(hair):
    for pattern, style in (
        ("bun|topknot|ponytail", "bun"),
        ("bob|chin.length", "bob"),
        ("long|wavy|waves|braid", "waves"),
        ("curl|coils|afro", "coils"),
        ("crop|buzz|spik", "crop"),
        ("bangs|fringe", "bob"),
    ):
        if re.search(pattern, hair):
            return style
    return "sweep"


def _outfit(info, garment, c):
    top = info["top"].lower()
    kind = garment.get("top", "")
    if "hood" in top or "hood" in info["headwear"].lower() or kind == "hoodie":
        return "zip" if _distance(c["inner"], c["top"]) > 72 else "hoodie"
    if "vest" in top or kind == "vest":
        return "puffer"
    if "varsity" in top or ("jacket" in top and _distance(c["top"], c["sleeve"]) > 106):
        return "varsity"
    if "coat" in top or kind == "coat":
        return "coat"
    if "stripe" in top:
        return "stripe"
    if re.search("t-shirt|tshirt|tee|short sleeve", top) or kind == "t-shirt":
        return "tee"
    if "cardigan" in top or kind == "cardigan":
        return "cardigan"
    if "jacket" in top or kind == "jacket":
        return "jacket" if visible(info["inner"]) else "field"
    if "shirt" in top or "blouse" in top or kind == "shirt":
        return "shirt"
    return "knit"


def to_design(image, info, evidence):
    """Pure mapping. No reference filenames, dataset IDs, example lookup or candidate scores."""
    info = info.copy()
    subject_image, _ = subject(image)
    if (
        info["framing"] == "upper"
        and subject_image.height > 2.5 * subject_image.width
        and visible(info["bottom"])
    ):
        info["framing"] = "full"
    garment = evidence.get("garment", {})
    c = _palette(image, info, garment)
    c.setdefault("top", (62, 84, 114))
    c.setdefault("inner", (243, 234, 216))
    c.setdefault("sleeve", c["top"])
    top = _outfit(info, garment, c)
    head = (info["headwear"] + " " + info["accessory"]).lower()
    wear = "none"
    for pattern, key in (
        ("blindfold|eye band", "band"),
        ("sunglass|shades", "shades"),
        ("glasses|spectacles", "specs"),
        ("beret", "beret"),
        ("hood", "hood"),
    ):
        if re.search(pattern, head):
            wear = key
            break
    hair = _haircut(info["hair"].lower())
    eyes = evidence.get("regions", {}).get("eyes", {})
    facial = eyes.get("cues", {}).get("facial_hair", {})
    beard = bool(re.search(FACIAL_HAIR, head)) and facial.get("present", 0) > facial.get(
        "absent", 0
    )
    if wear == "hood" and _distance(c["hair"], c["top"]) < 36:
        c["hair"] = hint(info["hair"]) or (50, 38, 39)
    lower = info["bottom"].lower()
    legs = (
        "pleats"
        if re.search("skirt|dress", lower)
        else "wide"
        if "wide" in lower
        else "cargo"
        if "cargo" in lower
        else "jeans"
    )
    footwear = info["shoes"].lower()
    shoe = (
        "boots"
        if "boot" in footwear
        else "loafers"
        if re.search("loafer|flat|heel", footwear)
        else "sneakers"
    )
    stockings = c.get("stockings")
    tights = legs == "pleats" and stockings is not None and _distance(stockings, c["face"]) > 78
    iris = hint(info["eyes"]) or (79, 51, 40)
    return dict(
        version="4.1",
        haircut=hair,
        wear=wear,
        top=top,
        legs=legs,
        footwear=shoe,
        beard=beard,
        finish=True,
        skin=to_hex(c["face"]),
        hair=to_hex(c["hair"]),
        iris=to_hex(iris),
        outer=to_hex(c["top"]),
        inner=to_hex(c.get("stripe", c["inner"])),
        cloth=to_hex(c.get("bottom", (54, 59, 73))),
        shoe=to_hex(c.get("shoes", (63, 48, 43))),
        sleeve=to_hex(c["sleeve"] if top in {"varsity", "puffer"} else c["top"]),
        scarf=c.get("tail", "none"),
        accent=to_hex(c.get("scarf", c.get("hat", c["inner"]))),
        tights=to_hex(stockings) if tights else None,
    )


def read_design(reference, reviewer):
    image = prepare(reference)
    evidence = {}
    info = analyze(image, details=True, reviewer=reviewer, audit=evidence, garment=True)
    evidence["image"] = fingerprint(image)
    evidence["segmentation"] = image.info.get("segmentation", "uncertain")
    evidence["description"] = info
    return to_design(image, info, evidence), evidence
