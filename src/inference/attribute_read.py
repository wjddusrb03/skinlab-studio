"""Optional 3.7 reader. The renderer still consumes the ordinary 3.6 description.

No example lookup or editable model code. A crop may propose a label. Text-image
agreement and local pixel tests constrain which labels can change the description.
"""

import hashlib
import json
import re

import numpy as np
from PIL import Image, ImageOps

from src.inference.reference import layout, query_text, subject, visible
from src.inference.silhouette import silhouette
from src.inference.wardrobe import ANCHORS

AREAS = {"eyes": "눈 주변", "neck": "목과 어깨", "lower": "하의"}
KEYS = {"eyes": "cover", "neck": "neck", "lower": "garment"}
FACIAL_HAIR = r"\b(?:beard(?:ed)?|mustache|moustache|goatee)\b"
COLORS = set(ANCHORS) | {"grey", "dark blue", "dark gray", "light blue", "blonde"}


TASKS = {
    "eyes": (
        "What item, if any, covers both eyes? Look for separate lenses versus one "
        "uninterrupted cloth band. Use one word for the item (none, glasses, sunglasses, "
        "blindfold, bangs, hidden or unknown). Name the visible hair color separately. "
        'Return {"cover":"item","color":"item color","hair":"hair color"}'
    ),
    "neck": (
        "Identify the actual garment at the base of the neck and the back of the head. "
        "Give its visible color. Classify as collar, high collar, scarf, hood, none, hidden "
        'or unknown. Output {"neck":"garment","color":"color"}'
    ),
    "lower": (
        "What is the main lower body garment worn at the waist in this image? "
        "Classify as pants, shorts, skirt, dress, coat, hidden or unknown. Give the "
        "garment color and what is visible on the calves. "
        'Output {"garment":"type","color":"color","below":"calf covering"}'
    ),
}


def crops(image, frame):
    """Bounding boxes in prepared image coordinates, excluding most empty margins."""
    (x, y, right, bottom), fg, _ = silhouette(image)
    height = bottom - y
    head, waist = layout(image, frame)[1]
    if frame == "portrait":
        yield "eyes", (x, y, right, bottom)
        return
    windows = {
        "eyes": (0, head * 1.19),
        "neck": (0, max(head * 1.85, 0.32 if frame == "full" else 0.75)),
    }
    if frame == "full":
        windows["lower"] = (min(0.33, waist - 0.075), 0.89)
    for key, (start, end) in windows.items():
        a, b = y + int(start * height), min(bottom, y + round(end * height))
        columns = np.nonzero(fg[a:b, x:right])[1]
        if columns.size and b - a >= 12:
            lo, hi = x + int(columns.min()), x + int(columns.max()) + 1
            pad = max(2, round((b - a) * 0.05))
            yield (
                key,
                (
                    max(0, lo - pad),
                    max(0, a - pad),
                    min(image.width, hi + pad),
                    min(image.height, b + pad),
                ),
            )


def zoom(image, box):
    return ImageOps.contain(image.crop(box).convert("RGB"), (448, 448), Image.Resampling.LANCZOS)


LABELS = {
    "eyes": {
        "bare": ["a face with visible eyes", "a face with bangs and no glasses"],
        "glasses": ["a face wearing eyeglasses with clear lenses", "a face with spectacles"],
        "sunglasses": ["a face with dark sunglasses", "a face wearing black sunglasses"],
        "blindfold": ["a blindfolded face", "an opaque cloth blindfold covering both eyes"],
    },
    "neck": {
        "collar": ["wearing a shirt with a collar", "wearing a plain jacket"],
        "high collar": ["a high collar jacket", "wearing a turtleneck sweater"],
        "scarf": ["wearing a scarf around the neck", "wearing a knitted scarf"],
        "hood": ["wearing a hooded jacket", "wearing a hoodie with a hood"],
    },
    "lower": {
        "pants": ["wearing long trousers", "wearing pants"],
        "shorts": ["wearing shorts", "wearing short pants"],
        "skirt": ["wearing a skirt", "wearing a pleated skirt"],
        "dress": ["wearing a long dress", "wearing a long coat"],
    },
}


def classify(reviewer, tiles, *, facial_hair=False):
    import torch
    from src.inference.review import square

    groups = [(key, label, val) for key in tiles for label, val in LABELS[key].items()]
    texts = ["an anime character " + s for _, _, val in groups for s in val]
    if facial_hair:
        texts.extend(
            [
                "a portrait of a person with a beard",
                "a face with a beard and mustache",
                "a closeup of facial hair on chin",
                "a clean shaven portrait",
                "a person with a smooth chin",
                "a portrait of a smooth clean shaven face",
            ]
        )
    imgs = [square(im) for im in tiles.values()]
    tokens = reviewer.tokenizer(
        texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to("cuda")
    pix = reviewer.pre(images=imgs, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = reviewer.model(**tokens, **pix)
        sims = (out.image_embeds.float() @ out.text_embeds.float().T).cpu().numpy()
    result = {
        name: {
            label: round(float(scores[i * 2 : i * 2 + 2].mean()), 5)
            for i, (key, label, _) in enumerate(groups)
            if key == name
        }
        for name, scores in zip(tiles, sims, strict=True)
    }
    if facial_hair and "eyes" in tiles:
        vector = sims[list(tiles).index("eyes")]
        result["facial_hair"] = {
            "present": round(float(vector[-6:-3].mean()), 5),
            "absent": round(float(vector[-3:].mean()), 5),
        }
    return result


def eye_band(tile):
    """A dark, continuous strip with lighter skin below, as opposed to two lenses."""
    p = np.asarray(tile.resize((100, 100)).convert("RGB"), dtype=float)
    gray = p @ [0.299, 0.587, 0.114]
    best = None
    for y in range(32, 64):
        # The bridge between two lenses must also pass; ignore small outer margins.
        band = gray[y : y + 10, 34:66]
        if np.quantile(band, 0.95) > 103 or np.std(band) > 25:
            continue
        if gray[y + 12 : y + 24, 39:61].mean() < band.mean() + 55:
            continue
        best = p[y : y + 10, 34:66].reshape(-1, 3)
        break
    if best is None:
        return None
    color = np.median(best, axis=0).astype(int)
    return "navy" if color[2] - color[0] > 27 else "black"


def hem_signal(image):
    """Look for fabric crossing the center above a narrower pair of legs."""
    im, mask = subject(image)
    h, w = mask.shape
    if h < 100 or w < 24 or h < w * 1.5 or image.info.get("segmentation") == "uncertain":
        return None
    arr = np.asarray(im.convert("RGB"), dtype=float)
    # Locate calves within the silhouette. Exclude outlying detached props.
    cy = slice(int(0.74 * h), int(0.81 * h))
    yy, xx = np.nonzero(mask[cy])
    if len(xx) < 24:
        return None
    center = int(np.median(xx))
    rad = max(5, round((np.percentile(xx, 95) - np.percentile(xx, 5)) * 0.82))
    band = slice(max(0, center - rad), min(w, center + rad))
    width = mask[:, band].sum(axis=1).astype(float)
    k = max(2, int(h * 0.025))
    best = None
    for y in range(int(h * 0.49), int(h * 0.72)):
        before = width[y - 2 * k : y - k].mean()
        after = width[y + k : y + 2 * k].mean()
        if before < 0.40 * rad * 2 or after < 0.17 * rad * 2 or after >= before * 0.78:
            continue
        skirt = arr[y - 2 * k : y - k, band][mask[y - 2 * k : y - k, band]]
        legs = arr[y + k : y + 2 * k, band][mask[y + k : y + 2 * k, band]]
        contrast = np.linalg.norm(np.median(skirt, axis=0) - np.median(legs, axis=0))
        score = 1 - after / before
        if contrast > 18 and (best is None or score > best[0]):
            best = (score, y / h, np.median(legs, axis=0).max(), np.median(skirt, axis=0))
    if best is None:
        return None
    return {
        "drop": round(float(best[0]), 3),
        "y": round(float(best[1]), 3),
        "dark": bool(best[2] < 120),
        "rgb": best[3].astype(int).tolist(),
    }


def decode(key, text):
    try:
        data, _ = json.JSONDecoder().raw_decode(text[text.index("{") :])
    except (ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    options = {
        "cover": {"none", "bare", "glasses", "sunglasses", "blindfold", "bangs"},
        "neck": {"hood", "scarf", "collar", "high collar", "none"},
        "garment": {"skirt", "dress", "pants", "shorts", "coat"},
        "color": COLORS,
        "hair": COLORS,
        "below": {"tights", "stockings", "socks", "boots", "bare", "pants"},
    }
    result = {}
    for k in (KEYS[key], "color", "hair" if key == "eyes" else "below"):
        val = data.get(k)
        if isinstance(val, str):
            val = val.strip().lower()
            if val in options[k] | {"unknown", "hidden"}:
                result[k] = val
    return result


def localized_color(tile, name):
    # Check a pale crown independently before replacing an existing hair colour.
    if name not in {"white", "silver", "gray", "grey"}:
        return False
    p = np.asarray(tile.resize((80, 80)), dtype=float)[10:26, 25:55]
    return float(((p.min(2) > 148) & (p.min(2) < 246) & (np.ptp(p, axis=2) < 52)).mean()) > 0.32


def decide(key, item, desc):
    """Mutate only allowlisted fields of a copy, returning an explanation for the UI."""
    detail = item["detail"]
    label = detail.get(KEYS[key], "unknown")
    scores = item["similarities"]
    ordered = sorted(scores, key=scores.get, reverse=True)
    first = ordered[0]
    gap = scores[first] - scores[ordered[1]]
    cues = item["cues"]
    if label == "hidden":
        return "hidden", "가려진 부위라 이전 설명을 유지했어요."
    if key == "eyes":
        wear = (desc["headwear"] + " " + desc["accessory"]).lower()
        if re.search(
            r"\b(?:glasses|eyeglasses|sunglasses|spectacles|helmet|hat|mask|cap|goggles)\b", wear
        ):
            return "keep", "기존 안경이나 머리 장식을 유지했어요."
        if first == "bare" and label != "blindfold":
            return "keep", "눈가리개를 추가할 근거가 없어요."
        band = cues["band"]
        # In side views a continuous visor and sunglasses are hard to distinguish.
        close = scores["blindfold"] >= scores[first] - 0.015
        if band and (
            (label == "blindfold" and first == "blindfold" and gap >= 0.005)
            or (
                label in {"sunglasses", "glasses", "blindfold"}
                and first in {"blindfold", "sunglasses"}
                and close
                and not visible(desc["eyes"])
            )
        ):
            desc["headwear"] = band + " blindfold"
            desc["eyes"] = "unknown"
            if cues["pale_crown"]:
                desc["hair"] = detail["hair"]
            return (
                "apply",
                "양쪽 눈 위로 짙은 띠가 이어지고 아래에서 밝기가 바뀌어 눈가리개로 읽었어요.",
            )
        if first in {"glasses", "sunglasses"} and label == first and not band:
            return "keep", "렌즈가 나뉘어 보여 눈가리개를 추가하지 않았어요."
        return "hold", "렌즈와 천을 확실히 구분하지 못해 그대로 뒀어요."
    if key == "neck":
        top = desc["top"].lower()
        existing = " ".join(desc[k] for k in ("top", "inner", "accessory")).lower()
        if label == "hood" and first == "hood" and gap >= 0.005 and "scarf" not in existing:
            shade = detail.get("color", "unknown")
            if shade == "red" and "red hood" not in top and cues["red_fabric"]:
                desc["top"] = (
                    (top[:70] + " with red hood") if visible(top) else "jacket with red hood"
                )
            elif "hood" not in top:
                desc["top"] = ("hooded " + top)[:85] if visible(top) else "hooded jacket"
            action = "apply" if desc["top"].lower() != top else "keep"
            return action, "확대 판독과 옷 형태 비교가 모두 후드를 지지했어요."
        if label == "scarf" and first == "scarf":
            return "keep", "두 판독이 목도리로 일치했어요. 접힌 후드와 혼동할 수 있어요."
        if first == "hood" or label == "hood" or "hood" in top:
            return "hold", "후드 형태를 확정하기 어려워 목 주변을 유지했어요."
        return "keep", "후드를 새로 추가하지 않았어요."
    hem = cues["hem"]
    lower = desc["bottom"].lower()
    if "skirt" in lower and first == "skirt":
        return "keep", "기존 치마 설명과 일치해요."
    if (
        "dress" in lower
        or "coat" in lower
        or ("coat" in desc["top"].lower() and "long" in desc["top"].lower())
    ):
        return "hold", "긴 겉옷이나 원피스의 옷단일 수 있어요."
    if first == "skirt" and hem and label in {"skirt", "pants"}:
        if label == "pants" and hem["drop"] < 0.40:
            return "hold", "바지 판독을 뒤집을 만큼 옷단이 뚜렷하지 않아요."
        rgb = np.array(hem["rgb"])
        color = detail.get("color", "unknown")
        if label != "skirt" or not visible(color):
            color = min(ANCHORS, key=lambda n: np.linalg.norm(rgb - ANCHORS[n]))
        desc["bottom"] = color + " skirt" + (", dark tights" if hem["dark"] else "")
        return "apply", "다리 위에서 옷단이 끊기고 폭이 좁아져 치마로 읽었어요."
    if label in {"pants", "shorts"} and first == label and "skirt" not in lower:
        return "keep", "두 다리로 갈라지는 하의로 확인했어요."
    return "hold", "치맛단과 바지의 경계를 확정하기 어려워 기존 하의를 유지했어요."


def fingerprint(image):
    return hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()


def inspect(model, processor, reviewer, image, info):
    boxes = dict(crops(image, info["framing"]))
    tiles = {key: zoom(image, box) for key, box in boxes.items()}
    desc = info.copy()
    beard = bool(re.search(FACIAL_HAIR, info["accessory"], re.I))
    record = {
        "version": "3.7",
        "source": "auto",
        "image": fingerprint(image),
        "size": list(image.size),
        "baseline": info.copy(),
        "description": desc,
        "regions": {},
    }
    scores = classify(reviewer, tiles, facial_hair=beard) if tiles else {}
    for key, tile in tiles.items():
        try:
            answer = query_text(
                model,
                processor,
                tile,
                "Ignore any writing. Answer in English with just one JSON object. " + TASKS[key],
                budget=72,
            )
            detail = decode(key, answer)
        except ValueError:
            detail = {}
        if key == "eyes":
            cues = {"band": eye_band(tile), "pale_crown": localized_color(tile, detail.get("hair"))}
        elif key == "neck":
            r, g, b = np.asarray(tile, dtype=float).transpose(2, 0, 1)
            cues = {"red_fabric": bool(((r > 100) & (r > 1.6 * g) & (r > 1.6 * b)).mean() > 0.018)}
        else:
            cues = {"hem": hem_signal(image)}
        entry = {
            "box": list(boxes[key]),
            "similarities": scores[key],
            "detail": detail,
            "cues": cues,
        }
        before = desc.copy()
        if detail.get(KEYS[key], "unknown") == "unknown":
            action, reason = "hold", "확대 답변이 모호해 기존 설명을 유지했어요."
        else:
            action, reason = decide(key, entry, desc)
        if key == "eyes" and beard:
            evidence = scores["facial_hair"]
            cues["facial_hair"] = evidence
            if evidence["absent"] - evidence["present"] > 0.015 and re.fullmatch(
                r"(?:(?:light|dark|black|brown|short|long|gray|grey|white|red|small) )*"
                + FACIAL_HAIR,
                desc["accessory"],
                re.I,
            ):
                desc["accessory"] = "unknown"
                action = "apply"
                reason += " 수염의 근거가 약해 수염을 그리지 않도록 했어요."
        entry.update(
            action=action, reason=reason, changed=[k for k in desc if desc[k] != before[k]]
        )
        record["regions"][key] = entry
    return record


def explanation(audit):
    if not audit:
        return ""
    if audit["source"] == "manual":
        return "직접 입력한 설명을 사용했어요. 자동 판독으로 덮어쓰지 않았어요."
    labels = {"apply": "반영", "keep": "유지", "hold": "보류", "hidden": "가려짐"}
    lines = []
    for key, title in AREAS.items():
        item = audit["regions"].get(key)
        if item is None:
            lines.append(f"{title} · 분석 범위 밖")
        else:
            lines.append(f"{title} · {labels[item['action']]}　{item['reason']}")
    return "\n".join(lines)
