"""Make an offline blind comparison and archive each personalized version."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.compare_wardrobe import KEYS
from scripts.pack_paired import item, png

README = """Skin Lab 2.8

index.html을 브라우저에서 여세요. 인터넷이나 별도 설치가 필요 없습니다.
지난번 고른 스킨과 그 스킨에서 파생된 두 버전을 순서를 섞어 보여 줍니다.
한 장씩 고른 뒤 결과를 공개하면 개별 PNG를 받을 수 있습니다.
복사한 텍스트와 저장한 JSON에는 원화별 선택 정보가 담깁니다. 외부로 자동 전송하지 않습니다.

picks 폴더에 지난번 선택한 6개 스킨 원본을 모았습니다. 모두 Classic입니다.
samples/1부터 samples/6까지 각 폴더에 다음 파일이 있습니다.
  ref.png       참고 원화
  selected.png  2.7에서 직접 선택한 스킨
  coat.png      머리와 하의를 보존하고 상의 및 팔에 새 도안을 적용한 스킨
  full.png      의상, 머리, 하의 중 지원하는 부위를 전체적으로 적용한 스킨
  models        3D 모델 GLB
  renders       앞뒤 렌더와 Blender 프로젝트
  profile.json  인식 문장, 추출 색 및 수정한 부위
scores.json은 원화 유사도입니다. 선호도와 일치하지 않을 수 있습니다.
check.json은 별도 6장에 같은 절차를 적용한 결과입니다. SlimDemo.zip의 예제는 Slim입니다.

소스는 별도 ZIP입니다. 기존 가중치와 학습 데이터는 포함하지 않습니다.
자세한 사용법은 v2.8 소스의 docs/legacy.md를, 모델 관련 고지는 NOTICE를 참고하세요.
"""


def pack(folder, target):
    source = folder / "review"
    raw = (source / "scores.json").read_bytes()
    rows = json.loads(raw)["rows"]
    if len(rows) != 6 or target.with_suffix(".html").exists():
        raise ValueError("Expected six references and an unused destination")
    cases = []
    for i, r in enumerate(rows):
        root = source / str(i)
        entry = dict(ref=png(root / "ref.png"))
        for k in KEYS:
            entry[k] = item(root / (k + ".png"), root / "renders" / k, r["scores"][k])
        cases.append(entry)
    data = dict(id=hashlib.sha256(raw).hexdigest()[:16], cases=cases, version="2.8")
    template = Path(__file__).with_name("paired_compare.html").read_text(encoding="utf-8")
    html = template.replace("/*SKIN_DATA*/null", json.dumps(data, allow_nan=False))
    html = html.replace("Skin Lab 2.7 · 원화와 비교", "Skin Lab 2.8 · 선택한 스킨과 비교").replace(
        "SKIN LAB &nbsp; 2.7", "SKIN LAB &nbsp; 2.8"
    )
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("index.html", html)
        z.writestr("README_KO.txt", README)
        z.write("NOTICE")
        z.write(source / "scores.json", "scores.json")
        if (folder / "check/scores.json").is_file():
            z.write(folder / "check/scores.json", "check.json")
        if (folder / "SlimDemo.zip").is_file():
            z.write(folder / "SlimDemo.zip", "SlimDemo.zip")
        for i in range(len(rows)):
            root = source / str(i)
            z.write(root / "selected.png", f"picks/skin-{i + 1:02d}.png")
            files = ["ref.png", "profile.json"]
            for k in KEYS:
                files.extend([k + ".png", f"models/{k}.glb"])
                files.extend(f"renders/{k}/" + s for s in ("front.png", "back.png", "skin.blend"))
            for name in files:
                z.write(root / name, f"samples/{i + 1}/{name}")
    target.with_suffix(".html").write_bytes(html.encode("utf-8"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    pack(args.folder, args.target)
