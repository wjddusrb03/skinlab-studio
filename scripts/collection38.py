"""Export the local 3.8 experiment as a private offline selector and PNG archive."""

import base64
import io
import itertools
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from scripts.collection36 import LABELS
from scripts.collection37 import NAMES, asset
from src.data.skin_arms import convert_arms
from src.inference.feature_plan import AREAS, apply, design, digest, regions, scope
from src.inference.reference import prepare


def read(path):
    return json.loads(path.read_bytes())


def verify_combinations(base, ops):
    """Recheck every lock tuple and feature selection on both UV layouts."""
    for arm in ("classic", "slim"):
        atlas = convert_arms(base, "classic", arm)
        before = np.array(atlas)
        full = np.asarray(apply(atlas, arm, ops)[0])
        masks = regions(arm)
        for choice in itertools.product((False, True), repeat=len(AREAS)):
            locked = [k for k, v in zip(AREAS, choice, strict=True) if v]
            result, _ = apply(atlas, arm, ops, locked=locked)
            expected = before.copy()
            for name in AREAS:
                if name not in locked:
                    expected[masks[name]] = full[masks[name]]
            if not np.array_equal(expected, np.asarray(result)):
                raise ValueError(f"Unexpected edit with {arm} locks {locked}")
        for bits in itertools.product((False, True), repeat=len(ops)):
            enabled = [op["key"] for op, v in zip(ops, bits, strict=True) if v]
            result, _ = apply(atlas, arm, ops, enabled=enabled)
            expected = before.copy()
            for key in enabled:
                mask = scope(key, arm)
                expected[mask] = full[mask]
            if not np.array_equal(expected, np.asarray(result)) or not np.array_equal(
                before, np.asarray(atlas)
            ):
                raise ValueError(f"Unexpected {arm} combination {enabled}")


def build(root=Path("eval/lab38"), output=Path("..")):
    scores = read(root / "scores.json")
    items = []
    renders = {}
    held = []
    manifest = {}
    codes = [f"x{i:02d}" for i in range(1, 13)] + [f"r{i:02d}" for i in range(1, 7)]
    if set(scores) != set(codes):
        raise ValueError("Expected all 18 local original artworks")
    with ZipFile(output / "SkinLab_3_8_PNG.zip", "w", ZIP_DEFLATED) as bundle:
        for code in codes:
            cur = scores[code]
            report = cur["report"]
            folder = root / code / "all"
            idx = int(code[1:]) - 1
            if code.startswith("x"):
                ref = root.parent / "lab37/dev" / (code + ".png")
                source = root.parent / "lab37" / code / "new.png"
                info = read(source.with_name("auto.json"))["description"]
                name = NAMES[idx]
                version = "3.7"
            else:
                ref = root.parent / "lab35" / code[1:] / "ref.png"
                source = root.parent / "lab36/Reference" / (code[1:] + ".png")
                info = read(ref.with_name("info.json"))
                name = LABELS["reference"][idx]
                version = "3.6"
            base = Image.open(source).convert("RGBA")
            ops = design(prepare(Image.open(ref)), info, report["observations"])
            if (
                digest(np.asarray(base)) != report["source_sha256"]
                or read(folder / "edit_plan.json") != report
            ):
                raise ValueError("Baseline or run changed for " + code)
            verify_combinations(base, ops)
            variants = {}
            keys = [op["key"] for op in ops]
            if len(keys) > 2 or set(cur["views"]) != {"old", "new", *keys}:
                raise ValueError("Unsupported choice set " + code)
            manifest[code] = dict(title=name, baseline=version, report=report)
            if not report["changed"]:
                if keys or report["source_sha256"] != report["result_sha256"]:
                    raise ValueError("Inconsistent unchanged data " + code)
                held.append(code.upper() + " " + name)
                continue
            for key in ["old", "new"] + (keys if len(keys) > 1 else []):
                selected = {"old": [], "new": keys}.get(key, [key])
                result, log = apply(base, "classic", ops, enabled=selected)
                digest_id = cur["views"][key]
                if digest_id != log["result_sha256"][:16]:
                    raise ValueError("Stale Blender render " + code + key)
                if key == "new" and (
                    log["result_sha256"] != report["result_sha256"]
                    or result.tobytes() != Image.open(folder / "skin.png").convert("RGBA").tobytes()
                ):
                    raise ValueError("Unexpected new PNG " + code)
                if digest_id not in renders:
                    renders[digest_id] = [
                        asset(root / "renders" / digest_id / (s + ".png"))
                        for s in ("front", "back")
                    ]
                buf = io.BytesIO()
                result.save(buf, format="PNG")
                raw = buf.getvalue()
                variants[key] = dict(
                    id=digest_id,
                    score=round(cur["scores"][key], 5),
                    pixels=log["changed"],
                    png=base64.b64encode(raw).decode("ascii"),
                )
                prefix = {"old": "baseline", "new": "all"}.get(key, "single")
                bundle.writestr(f"{prefix}/{code}_{key}_classic.png", raw)
            bundle.write(ref, "inputs/" + code + ".png")
            bundle.write(folder / "mask.png", "changes/" + code + "_mask.png")
            items.append(
                dict(
                    code=code.upper(),
                    name=name,
                    version=version,
                    art=asset(ref),
                    ops=report["operations"],
                    variants=variants,
                )
            )
        bundle.writestr("results.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        bundle.writestr(
            "README_KO.txt",
            "Skin Lab 3.8  |  Classic · 64 × 64 PNG\n\n"
            "all 폴더에 보완을 모두 적용한 11장이 있습니다. baseline 폴더에는 같은 번호의 기준 스킨이 있습니다.\n"
            "single 폴더에는 X02, X09, X10의 두 제안을 한 가지씩 적용한 파일이 있습니다.\n"
            "X02 band 눈가리개 / blazer 재킷, X09 shirt 셔츠 / pleats 치마, X10 buttons 단추 / pleats 치마\n"
            "inputs는 창작 원화입니다. changes는 바뀐 좌표가 흰색인 마스크이며 스킨으로 사용할 수 없습니다.\n"
            "results.json에는 전체 18장의 판독 결과, 변경 영역 및 픽셀 해시가 있습니다. 해시는 RGBA 바이트 기준입니다.\n"
            "X는 3.7 자동본, R은 3.6의 턱선을 정리한 이전 창작 예제가 기준입니다. 뒷면은 추정한 모습입니다.\n"
            "X05와 X08은 기존 전신 판독 오류가 남아 있어 머리나 목 외의 옷과 피부색은 원화와 다를 수 있습니다.\n"
            "보완을 적용하지 않은 원화는 다음 7장입니다.\n" + " / ".join(held) + "\n",
        )
    data = dict(items=items, renders=renders, held=held)
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    (output / "SkinLab_3_8.html").write_text(page.replace("/*DATA*/null", payload), encoding="utf8")


if __name__ == "__main__":
    build()
