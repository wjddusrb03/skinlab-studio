"""Portable offline review for either a live wardrobe run or an archived set."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

README = """Skin Lab 2.9 · 머리와 하의 조합 실험

index.html을 브라우저에서 연 뒤 원하는 스킨을 고르세요.
처음에는 원화를 가리고 실제로 쓰고 싶은 스킨을 고릅니다.
두 번째는 원화와 가장 닮은 스킨을 고릅니다. 모든 선택 후에 결과가 공개됩니다.
머리 또는 하의 버튼을 누르면 모든 후보의 해당 부위를 확대할 수 있습니다.
결과 화면에서 64×64 PNG를 내려받거나 선택 기록을 복사할 수 있습니다.
브라우저의 저장 설정에 따라 이어하기가 제한될 수 있어요. 결과 JSON을 따로 보관하세요.

picks 폴더에는 2.8에서 직접 선택한 원본 PNG가 들어 있습니다.
samples의 번호는 원화 번호입니다. 모든 조합은 동일한 상의와 팔을 씁니다.
coat는 이전 머리와 하의를 유지합니다. head와 legs는 해당 부위만 추가로 바꿉니다.
full은 지원되는 부위를 모두 바꿉니다. 변화가 없는 부위는 조합에서 제외합니다.
models 폴더는 GLB, renders 폴더는 앞뒤 이미지와 편집용 Blender 프로젝트입니다.
scores.json에서 index는 0부터 시작합니다. previous_scores는 2.8의 기록이며 scores는 2.9에서 다시 측정했습니다.
changes는 64×64 텍스처에서 달라진 RGBA 픽셀 수입니다. 화면에 보이는 픽셀 수와 다를 수 있습니다.
CLIP은 원화와 렌더링한 이미지의 유사도입니다. 결과가 선호도를 보장하지 않습니다.
이 파일에는 생성 모델이나 프로그램 설치 파일이 없습니다. 관련 고지는 NOTICE를 참고하세요.
"""


def png(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def sample(folder, keys, arm, changes=None, scores=None, previous=None):
    if arm not in ("classic", "slim") or any(
        key not in ("selected", "coat", "head", "legs", "full") for key in keys
    ):
        raise ValueError("Unknown body or candidate")
    items = {}
    for key in keys:
        path = folder / "renders" / key
        items[key] = dict(
            png=png(folder / (key + ".png")),
            front=png(path / "front.png"),
            back=png(path / "back.png"),
            score=(scores or {}).get(key),
        )
    return dict(
        ref=png(folder / "ref.png"), arm=arm, items=items, changes=changes, previous=previous
    )


def page(cases):
    if not cases or any(len(c["items"]) < 2 for c in cases):
        raise ValueError("Expected two or more choices for every scene")
    content = json.dumps(cases, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    identity = hashlib.sha256(content.encode()).hexdigest()[:20]
    template = Path(__file__).with_name("dual_compare.html").read_text(encoding="utf-8")
    return template.replace(
        "/*SKIN_DATA*/null", '{"id":"' + identity + '","cases":' + content + "}"
    )


def pack(source, target):
    rows = json.loads((source / "scores.json").read_bytes())["rows"]
    cases = [
        sample(
            source / str(i), list(r["scores"]), r["arm"], r["changes"], r["scores"], r["previous"]
        )
        for i, r in enumerate(rows)
    ]
    html = page(cases).encode()
    if target.with_suffix(".html").exists() or target.suffix != ".zip":
        raise ValueError("Provide a fresh ZIP and HTML destination")
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("index.html", html)
        z.writestr("README_KO.txt", README)
        z.write("NOTICE")
        z.write(source / "scores.json", "scores.json")
        for i, r in enumerate(rows):
            folder = source / str(i)
            if (folder / "pick.png").exists():
                z.write(folder / "pick.png", f"picks/skin-{i + 1:02d}.png")
            names = ["ref.png"]
            for key in r["scores"]:
                names.extend([key + ".png", f"models/{key}.glb"])
                names.extend(f"renders/{key}/" + n for n in ("front.png", "back.png", "skin.blend"))
            for name in names:
                z.write(folder / name, f"samples/{i + 1}/{name}")
    target.with_suffix(".html").write_bytes(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    pack(args.source, args.target)
