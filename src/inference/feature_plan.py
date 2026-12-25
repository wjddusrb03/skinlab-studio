"""Reference-informed, bounded edits over an existing Classic or Slim PNG.

All proposals are derived from image observations. The verified baseline stays immutable.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.atelier import AREAS, regions
from src.inference.details import block
from src.inference.reference import subject, query_text
from src.inference.retouch import validate_skin
from src.inference.wardrobe import fill, hint

SIDES = ("front", "left", "right", "back")
ALL = slice(None)
LABELS = {
    "band": "눈가리개 색",
    "hood": "머리에 쓴 후드",
    "scarf": "목도리 끝과 주름",
    "knit": "목폴라의 골지",
    "shirt": "셔츠 깃과 소매",
    "blazer": "재킷 깃과 여밈",
    "buttons": "단추와 옷섶",
    "snaps": "양쪽 스냅 단추",
    "pleats": "치마 주름과 밑단",
}
REGION = {
    k: ("head" if k in {"band", "hood"} else "legs" if k == "pleats" else "coat") for k in LABELS
}
ALLOWED = {
    "top": {"shirt", "jacket", "vest", "hoodie", "cardigan", "coat", "sweater", "dress", "t-shirt"},
    "neck": {"shirt collar", "lapels", "turtleneck", "scarf", "hood", "none"},
    "fastener": {"buttons", "zipper", "none"},
}


QUESTION = (
    "Ignore any text. Look at the upper body of this illustration. Classify the clothes. "
    "Return one JSON object in English. top is the outer garment (shirt, jacket, vest, "
    "hoodie, cardigan, coat, sweater, dress, unknown). neck is the visible neck detail "
    "(shirt collar, lapels, turtleneck, scarf, hood, none, unknown). "
    "fastener is one of buttons, zipper, none, unknown. "
    'Use {"top":"...","neck":"...","fastener":"..."}'
)


def torso(image, info):
    """Read the shoulders and the torso together, retaining both coat edges."""
    from PIL import ImageOps

    crop, mask = subject(image)
    h, w = mask.shape
    if info["framing"] == "portrait":
        return None
    tall = h > w * 2.45 or info["framing"] == "full"
    a, b = (0.09, 0.56) if tall else (0.24, 0.97)
    region = crop.crop((0, int(a * h), w, int(b * h)))
    return ImageOps.contain(region, (448, 448), Image.Resampling.LANCZOS)


def decode_garment(raw):
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[raw.index("{") :])
    except (ValueError, RecursionError):
        return {}
    if not isinstance(obj, dict):
        return {}
    return {
        key: obj[key].strip().lower()
        for key, opts in ALLOWED.items()
        if isinstance(obj.get(key), str) and obj[key].strip().lower() in opts
    }


def read_garment(model, processor, image, info):
    crop = torso(image, info)
    if crop is None:
        return {}
    try:
        text = query_text(model, processor, crop, QUESTION, budget=70)
    except ValueError:
        return {}
    return decode_garment(text)


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sample(pixels):
    return np.rint(np.median(pixels, axis=0)).astype(int).tolist()


def distance(a, b):
    return np.linalg.norm(np.subtract(a, b), axis=-1)


def lights(arr, mask):
    """Find vertically repeated small contrasting marks in the torso, not single highlights."""
    h, w = mask.shape
    x0, x1 = int(w * 0.25), int(w * 0.75)
    y0, y1 = int(h * 0.185), int(h * 0.47)
    patch = arr[y0:y1, x0:x1]
    if min(patch.shape[:2]) < 12:
        return []
    gray = patch.mean(axis=-1)
    k = max(2, round(h * 0.013))
    # Use the minimum contrast against four neighbours to ignore vertical seams.
    contrast = np.minimum.reduce(
        [gray - np.roll(gray, step, axis=ax) for ax in (0, 1) for step in (-k, k)]
    )
    hot = (contrast > 25) & mask[y0:y1, x0:x1]
    hot[:k] = hot[-k:] = False
    hot[:, :k] = hot[:, -k:] = False
    points = []
    for y, x in zip(*np.nonzero(hot), strict=True):
        if not hot[y, x]:
            continue
        stack = [(y, x)]
        hot[y, x] = False
        blob = []
        while stack:
            i, j = stack.pop()
            blob.append((i, j))
            for v, u in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if hot[v, u]:
                    hot[v, u] = False
                    stack.append((v, u))
        if not 1 <= len(blob) <= k * k * 3:
            continue
        yy, xx = np.array(blob).T
        if max(np.ptp(yy), np.ptp(xx)) > 2 * k:
            continue
        points.append(
            ((float(xx.mean()) + x0) / w, (float(yy.mean()) + y0) / h, sample(patch[yy, xx]))
        )
    clusters = []
    for x, _, color in points:
        matches = sorted(
            (p for p in points if abs(p[0] - x) < 0.052 and distance(p[2], color) < 92),
            key=lambda p: p[1],
        )
        run = []
        for p in matches:
            if not run or p[1] - run[-1][1] > 0.033:
                run.append(p)
        if len(run) >= 2 and run[-1][1] - run[0][1] > 0.055:
            clusters.append(
                {
                    "x": round(float(np.median([p[0] for p in run])), 3),
                    "count": len(run),
                    "color": sample([p[2] for p in run]),
                }
            )
    result = []
    for c in sorted(clusters, key=lambda c: -c["count"]):
        if not any(abs(c["x"] - d["x"]) < 0.065 for d in result):
            result.append(c)
    return result


def design(image, info, garment):
    """Emit typed operations only. No character names, case IDs or model-generated code."""
    from src.inference.attribute_read import hem_signal, eye_band, crops, zoom

    crop, mask = subject(image)
    h, w = mask.shape
    arr = np.asarray(crop.convert("RGB"), dtype=float)
    actions = []

    def propose(key, color, why, **kwargs):
        actions.append(dict(key=key, area=REGION[key], color=color, why=why, **kwargs))

    if min(h, w) < 24 or image.info.get("segmentation") == "uncertain":
        return []

    def pixels(y0, y1, x0=0.3, x1=0.7):
        zone = np.s_[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
        return arr[zone][mask[zone]]

    def tone(*box):
        p = pixels(*box)
        return sample(p) if len(p) >= 8 else None

    top = info["top"].lower()
    accessory = info["accessory"].lower()
    wear = info["headwear"].lower()
    kind = garment.get("top", "")
    neck = garment.get("neck", "")
    fastener = garment.get("fastener", "")
    # Keep a known opaque band. Do not promote bare eyes or two lenses to a band here.
    if "blindfold" in wear and not re.search("glasses|helmet|goggles", accessory):
        box = dict(crops(image, info["framing"])).get("eyes")
        if box and eye_band(zoom(image, box)):
            tile = np.asarray(zoom(image, box).resize((100, 100)), dtype=float)
            band = tile[33:70, 35:65]
            solid = band[band.mean(2) < 103]
            if len(solid) > 180:
                color = sample(solid)
                if max(color) - min(color) > 28:
                    propose(
                        "band",
                        color,
                        "눈 위로 이어진 천에서 색을 읽고 기존 띠의 명암만 유지했어요.",
                    )
    if (
        info["framing"] == "portrait"
        or (info["framing"] != "full" and h <= w * 2.45)
        or h < 110
        or h < w * 1.6
    ):
        return actions
    crown = tone(0.01, 0.04)
    top_rgb = tone(0.245, 0.35)
    if top_rgb is None:
        return actions
    if ("hood" in wear or "hood" in top) and kind == "hoodie" and crown and "blindfold" not in wear:
        # Check for one fabric colour from the crown to both sides of the face.
        stripes = []
        for y in range(round(0.065 * h), round(0.17 * h)):
            xs = np.flatnonzero(mask[y])
            if len(xs) > 12:
                p = arr[y, xs]
                k = max(2, len(p) // 5)
                stripes.append(
                    [np.mean(distance(p[:k], crown) < 78), np.mean(distance(p[-k:], crown) < 78)]
                )
        if (
            stripes
            and min(np.mean(stripes, axis=0)) > 0.33
            and np.ptp(crown) > 35
            and not re.search("hat|cap|helmet|glasses", wear)
        ):
            propose(
                "hood", crown, "정수리와 양옆에서 같은 천 색이 이어져 머리 겉층에 후드를 씌웠어요."
            )
    # A bright hanging scarf must extend below the collar, not just surround the neck.
    shade = hint(accessory)
    if "scarf" in accessory and neck == "scarf" and shade is not None:
        hit = (distance(arr, shade) < 82) & mask
        ya, yb = int(h * 0.225), int(h * 0.44)
        ys, xs = np.nonzero(hit[ya:yb, int(0.29 * w) : int(0.71 * w)])
        if len(xs) > h * w * 0.008 and np.ptp(ys) > 0.11 * h:
            xs += int(0.29 * w)
            propose(
                "scarf",
                sample(arr[ys + ya, xs]),
                "목 아래까지 내려오는 천을 따라 두께와 끝단을 구분했어요.",
                col=int(np.clip(round(float(np.median(xs)) / w * 8), 2, 5)),
            )
    elif neck == "turtleneck" and "sweater" in top and kind == "sweater":
        col = tone(0.16, 0.198)
        if col and distance(col, top_rgb) > 75 and np.ptp(col) > 62:
            propose("knit", col, "목둘레에서 상의와 다른 색을 확인해 골지와 접힌 끝을 넣었어요.")
    elif fastener == "buttons" and kind in {"jacket", "cardigan", "shirt", "coat"}:
        hue = hint(top)
        plain = top.strip() in {
            "white",
            "black",
            "blue",
            "green",
            "red",
            "purple",
            "yellow",
            "navy",
            "gray",
            "brown",
            "pink",
            "orange",
            "teal",
            "beige",
        }
        side = tone(0.24, 0.35, 0.14, 0.31)
        matches = (
            hue is not None
            and distance(hue, top_rgb) < 88
            and side
            and distance(side, top_rgb) < 45
        )
        rows = lights(arr, mask)
        if plain and matches and kind == "shirt" and neck == "shirt collar":
            propose(
                "shirt",
                top_rgb,
                "몸통과 팔에서 같은 천 색이 보여 셔츠 깃과 소매, 가운데 여밈을 정리했어요.",
            )
        elif plain and matches and kind == "jacket" and "white" in info["inner"].lower():
            propose("blazer", top_rgb, "상의 색과 안쪽 흰옷을 구별해 재킷의 깃과 여밈을 넣었어요.")
        elif (
            "varsity" in top
            and any(p["x"] < 0.46 for p in rows)
            and any(p["x"] > 0.54 for p in rows)
        ):
            propose(
                "snaps",
                sample([p["color"] for p in rows]),
                "양쪽 옷섶에 반복되는 밝은 단추와 밑단을 반영했어요.",
            )
        elif (
            rows
            and (len(rows) == 1 or rows[0]["count"] >= 2 * rows[1]["count"])
            and abs(rows[0]["x"] - 0.5) < 0.08
            and kind in top
            and "scarf" not in accessory
        ):
            propose(
                "buttons",
                rows[0]["color"],
                "가슴 중앙에서 밝은 점이 세로로 반복돼 한 줄 단추로 정리했어요.",
                count=min(4, rows[0]["count"]),
            )
    if "skirt" in info["bottom"].lower() and "gold trim" not in top and info["framing"] == "full":
        hem = hem_signal(image)
        if hem and hem["drop"] > 0.34 and hem["y"] > 0.60:
            propose(
                "pleats",
                hem["rgb"],
                "원화의 치마 폭이 좁아지는 높이를 기준으로 주름과 어두운 옷단을 넣었어요.",
                depth=int(np.clip(round((hem["y"] - 0.44) * 23), 4, 7)),
            )
    return actions


def scope(key, arm):
    """Independent bounds for each edit, including separate head and shoe locks."""
    p = get_body_parts(arm)
    ok = np.zeros((64, 64), dtype=bool)

    def part(name, side="front"):
        return block(ok, p, name, side)

    if key == "band":
        for plane in SIDES:
            part("hat", plane)[4:6] = True
    elif key == "hood":
        for plane in ("top", "back", "left", "right"):
            part("hat", plane)[:] = True
        f = part("hat")
        f[:1] = True
        f[:3, [0, 1, 6, 7]] = True
        f[3:7, [0, 7]] = True
    elif key == "pleats":
        for side in ("left", "right"):
            for plane in SIDES:
                part(side + "_pants", plane)[:7] = True
    elif key in ("shirt", "blazer"):
        for name in ("body", "jacket", "left_arm", "right_arm", "left_sleeve", "right_sleeve"):
            for plane in (*SIDES, "top"):
                part(name, plane)[: 10 if "_" in name else 12] = True
    elif key == "knit":
        for plane in SIDES:
            part("jacket", plane)[:3] = True
    elif key == "scarf":
        part("jacket")[:11] = True
    elif key == "snaps":
        part("jacket")[:11] = True
    elif key == "buttons":
        part("jacket")[1:11, 2:6] = True
    else:
        raise ValueError("지원하지 않는 보완 항목입니다.")
    if np.any(ok & ~regions(arm)[REGION[key]]):
        raise ValueError("보호 범위를 확인해 주세요.")
    return ok


def paint(arr, p, op):
    key, color = op["key"], op["color"]
    face = block(arr, p, "jacket")
    if key == "band":
        # Never lay a new band over an unrelated skin. Keep opacity and the original folds.
        band = block(arr, p, "hat")[4:6]
        if (band[..., 3] > 180).mean() < 0.9 or band[..., :3].mean() > 112:
            return
        for plane in SIDES:
            strip = block(arr, p, "hat", plane)[4:6]
            shade = np.clip(strip[..., :3].mean(2) / 50, 0.74, 1.21)
            active = (strip[..., 3] > 0) & (strip[..., :3].max(2) < 115)
            strip[active, :3] = np.clip(np.rint(shade[active, None] * color), 0, 255)
    elif key == "hood":
        # Raised seams on the outer layer leave the original head underneath.
        crown = block(arr, p, "hat", "top")
        back = block(arr, p, "hat", "back")
        for y in range(8):
            for x in range(8):
                fac = (0.79, 0.94, 1.02, 1.10, 0.89, 1.02, 0.94, 0.79)[x]
                fill(crown, y, x, color, fac * (1.04 if y < 3 else 0.94))
                fill(back, y, x, color, fac * (0.71 if y == 7 else 0.84 if y >= 5 else 0.94))
        for side in ("left", "right"):
            layer = block(arr, p, "hat", side)
            for y in range(8):
                for x in range(8):
                    ix = x if side == "left" else 7 - x
                    fac = (0.76, 1.01, 1.08, 0.98, 0.91, 0.99, 0.93, 0.82)[ix]
                    if y >= 5 and ix < y - 3:
                        fac *= 0.76
                    fill(layer, y, x, color, fac * (0.86 if y >= 6 else 1))
        front = block(arr, p, "hat")
        for x in range(8):
            fill(front, 0, x, color, 1.11 if x in (2, 3, 4, 5) else 0.98)
        for edge, inset in ((0, 1), (7, 6)):
            for y, level in enumerate((0.9, 1.02, 1.11, 1.04, 0.95, 0.86, 0.76)):
                fill(front, y, edge, color, level)
            fill(front, 1, inset, color, 0.84)
            fill(front, 2, inset, color, 0.64)
    elif key in ("blazer", "shirt"):
        # A separately selected shirt correction may replace sleeves, never hands.
        blazer = key == "blazer"
        for part, outer in (
            ("body", "jacket"),
            ("right_arm", "right_sleeve"),
            ("left_arm", "left_sleeve"),
        ):
            for plane in (*SIDES, "top"):
                tile = block(arr, p, part, plane)
                over = block(arr, p, outer, plane)
                length = min(tile.shape[0], 12 if part == "body" else 10)
                over[:length] = 0
                for y in range(length):
                    for x in range(tile.shape[1]):
                        value = (
                            (0.87, 1.03, 1, 0.95, 1.03, 1.06, 0.96, 0.87)[x]
                            if part == "body" and tile.shape[1] == 8
                            else (0.84, 1.03, 0.95, 0.89)[x]
                        )
                        value *= 1.06 if y < 2 else 0.89 if y == length - 1 else 1
                        fill(tile, y, x, color, value)
                if plane == "top":
                    over[:] = tile
                elif part != "body":
                    over[:2] = tile[:2]
                    fill(over, 8, ALL, color, 1.08)
                    fill(over, 9, ALL, color, 0.80)
                    fill(over, 6, 1, color, 0.86)
                else:
                    fill(over, 11, ALL, color, 0.73 if blazer else 0.82)
        body = block(arr, p, "body")
        for y in range(1, 11):
            fill(body, y, 4, color, 0.86)
            if blazer:
                fill(body, y, slice(3, 5), (244, 240, 232), 0.94 if y > 6 else 1.0)
                fill(face, y, 2, color, 0.79)
                fill(face, y, 5, color, 0.85)
        for x, step in ((1, 1), (6, -1)):
            fill(face, 0, x, color, 1.15)
            fill(face, 1, x, color, 0.86)
            fill(face, 1, x + step, color, 1.15)
            fill(face, 2, x + step, color, 1.05)
            fill(face, 3, x + step, color, 0.77)
        for y in (4, 7, 9):
            fill(face, y, 5 if blazer else 4, color, 0.54 if blazer else 0.63)
        if not blazer:
            fill(face, 0, slice(3, 5), color, 0.70)
            fill(face, 1, slice(3, 5), color, 0.85)
    elif key == "buttons":
        base = block(arr, p, "body")
        cloth = sample(base[2:10, 1:7, :3].reshape(-1, 3))
        for y in range(1, 11):
            fill(face, y, 3, cloth, 0.78)
            fill(face, y, 4, cloth, 1.10)
        for y in np.linspace(3, 9, op["count"]).round().astype(int):
            fill(face, y, 4, color, 1.08)
    elif key == "snaps":
        red = sample(block(arr, p, "body")[3:9, 0, :3])
        for x, step in ((1, 1), (6, -1)):
            for y in range(1, 10):
                fill(face, y, x, red, 0.9 if y % 3 else 1.05)
            for y in (1, 4, 7, 9):
                fill(face, y, x, color, 1.15)
            fill(face, 0, x + step, color, 1.10)
            fill(face, 10, slice(0, 2) if x == 1 else slice(6, 8), color, 1.15)
    elif key == "knit":
        for plane in SIDES:
            tile = block(arr, p, "jacket", plane)
            for y in range(2):
                for x in range(tile.shape[1]):
                    fill(tile, y, x, color, (1.06 if x % 2 else 0.82) * (1.08 if y == 0 else 0.88))
        fill(face, 2, slice(2, 6), color, 0.78)
    elif key == "scarf":
        col = op["col"]
        # Clear only displaced scarf-coloured fringe, never the underlying jacket.
        section = face[2:10]
        nearby = distance(section[:, :, :3].astype(float), color) < 88
        section[nearby] = 0
        for x in range(8):
            fill(face, 0, x, color, 1.12 if x < 4 else 0.98)
            fill(face, 1, x, color, 0.79 if x in (0, 1, 6, 7) else 0.95)
        for y in range(2, 10):
            for dx, level in ((-1, 0.84), (0, 1.05), (1, 0.68)):
                fill(face, y, col + dx, color, level * (0.76 if y in (2, 8) else 1.0))
        for x in (col - 1, col + 1):
            fill(face, 10, x, color, 0.87)
    elif key == "pleats":
        depth = op["depth"]
        for side in ("left", "right"):
            for plane in SIDES:
                tile = block(arr, p, side + "_pants", plane)
                for y in range(depth):
                    for x in range(4):
                        ix = x if side == "right" else 3 - x
                        fac = (0.78, 1.14, 0.98, 0.68)[ix]
                        if y == 0:
                            fac = 0.72
                        elif y == depth - 1:
                            fac *= 0.77
                        elif y == depth - 2:
                            fac *= 1.1
                        fill(tile, y, x, color, fac)
    else:
        raise ValueError("알 수 없는 그리기 동작입니다.")


def apply(skin, arm, ops, *, locked=(), enabled=None):
    """Apply atomic proposals in order. Locks and conflicts reject whole proposals."""
    validate_skin(skin, arm)
    locked = frozenset(locked)
    enabled = None if enabled is None else frozenset(enabled)
    if locked - set(AREAS):
        raise ValueError("알 수 없는 잠금 부위입니다.")
    if enabled is not None and enabled - set(LABELS):
        raise ValueError("지원하지 않는 항목입니다.")
    masks = regions(arm)
    parts = get_body_parts(arm)
    before = np.asarray(skin.convert("RGBA"))
    after = before.copy()
    used = np.zeros((64, 64), bool)
    blocked = np.zeros_like(used)
    for name in locked:
        blocked |= masks[name]
    log = []
    for op in ops:
        key = op["key"]
        if key not in LABELS or op["area"] != REGION[key]:
            raise ValueError("보완 부위가 일치하지 않습니다.")
        allow = scope(key, arm)
        event = dict(op, title=LABELS[key], pixels=0)
        log.append(event)
        if np.any(allow & blocked):
            event["status"] = "locked"
            continue
        if enabled is not None and key not in enabled:
            event["status"] = "disabled"
            continue
        if np.any(allow & used):
            event["status"] = "conflict"
            continue
        candidate = after.copy()
        paint(candidate, parts, op)
        delta = np.any(candidate != after, axis=2)
        if np.any(delta & ~allow):
            raise ValueError("지정한 범위를 벗어난 수정입니다.")
        event.update(status="applied" if delta.any() else "unchanged", pixels=int(delta.sum()))
        if delta.any():
            used |= allow
            after = candidate
    changed = np.any(before != after, axis=2)
    if np.any(changed & (~used | blocked)):
        raise ValueError("보호된 픽셀이 변경되었습니다.")
    result = Image.fromarray(after)
    validate_skin(result, arm)
    report = dict(
        version="3.8",
        arm=arm,
        source_sha256=digest(before),
        result_sha256=digest(after),
        locked=sorted(set(locked)),
        operations=log,
        changed=int(changed.sum()),
        per_area={area: int((mask & changed).sum()) for area, mask in masks.items()},
        outside=0,
    )
    return result, report


def package(folder, skin, result, report):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    a, b = map(lambda im: np.asarray(im.convert("RGBA")), (skin, result))
    if digest(a) != report["source_sha256"] or digest(b) != report["result_sha256"]:
        raise ValueError("수정 기록과 이미지가 일치하지 않습니다.")
    skin.save(folder / "before.png")
    result.save(folder / "skin.png")
    Image.fromarray(np.any(a != b, axis=2).astype(np.uint8) * 255).save(folder / "mask.png")
    (folder / "edit_plan.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    with ZipFile(folder / "edit.zip", "w", ZIP_DEFLATED) as z:
        for name in ("before.png", "skin.png", "mask.png", "edit_plan.json"):
            z.write(folder / name, name)
