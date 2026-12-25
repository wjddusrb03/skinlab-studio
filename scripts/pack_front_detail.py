"""Build a portable blind test and an offline lab archive from a completed comparison."""

import argparse
import base64
from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED

from src.inference.front_detail import METHODS, WEIGHTS

USAGE = """Skin Lab 2.6

압축을 모두 풀고 index.html을 브라우저로 엽니다. 별도 프로그램이나 인터넷은 필요하지 않습니다.
각 원화에서 가장 닮은 후보를 고르고 다음 장면으로 이동하세요. 결과 확인 후 게임용 PNG를 내려받을 수 있습니다.
‘선택 기록 저장’을 누르면 이 기기에 JSON으로 저장됩니다. 선택 결과를 자동으로 전송하지 않습니다.

samples/0~5에는 차례대로 원화 1~6의 게임용 PNG, models/*.glb, renders/모델명/skin.blend와 앞뒤 렌더가 있습니다.
original은 기존 자동 생성의 선택본입니다. regression은 정면 복원, flow는 무늬 변형입니다. 18개 모두 Classic입니다.
SlimDemo.zip에는 Slim 후보 9개와 1회 수정 기록이, NoTemplate.zip에는 도안 없는 후보 3개가 들어 있습니다.
각 ZIP을 별도 폴더에 풀고 그 안의 index.html을 여세요.

현재 개발 폴더에는 이미 정면 보정 가중치가 있습니다.
다른 환경에서 사용하려면 checkpoints/front_detail 폴더를 v2.6 소스의 같은 위치에 복사한 뒤 웹 앱을 다시 실행하세요.
전체 앱에는 별도의 Python 환경과 기존 생성 모델들이 필요합니다. 기본 환경과 설치법은 소스의 docs/legacy.md를 참고하세요.

scores.json에서 유사도를, checkpoints/front_detail/*.json에서 RGB 복원 오차를 볼 수 있습니다.
replay에는 비교에 쓰인 원화와 기존 선택본이 있습니다. 학습용 원본 데이터와 SDXL 등 타사 가중치는 포함하지 않습니다.
이번 학습에서는 메타데이터에 mit로 표시된 두 데이터 원본의 일부를 사용했습니다.
https://huggingface.co/datasets/summykai/minecraft-skins-captioned-900k
https://huggingface.co/datasets/neurlang/Minecraft-Skins-Captioned-1M
각 스킨의 권리 관계를 개별 검증하지 않았습니다. 개인 실험용으로 사용하세요. 생성 모델 관련 고지는 NOTICE를 참고하세요.
"""


def gallery(bench, report, embed=False):
    items = []

    def url(path):
        if embed:
            return "data:image/png;base64," + base64.b64encode((bench / path).read_bytes()).decode(
                "ascii"
            )
        return "samples/" + path

    for i, row in enumerate(report["rows"]):
        if row["index"] != i or row["arm"] != "classic":
            raise ValueError("Expected ordered Classic runs")
        item = {"ref": url(f"{i}/ref.png")}
        for key in ("original", *METHODS):
            folder = f"{i}/renders/{key}"
            item[key] = dict(
                front=url(folder + "/front.png"),
                back=url(folder + "/back.png"),
                png=url(f"{i}/{key}.png"),
                score=float(row["scores"][key]),
            )
        items.append(item)
    if not items:
        raise ValueError("No samples")
    template = Path(__file__).with_name("front_compare.html").read_text(encoding="utf-8")
    return template.replace("/*CASES*/[]", json.dumps(items, allow_nan=False))


def pack(data, target):
    bench = data / "benchmark"
    report = json.loads((bench / "scores.json").read_text(encoding="utf-8"))
    target.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("index.html", gallery(bench, report))
        z.writestr("README_KO.txt", USAGE)
        z.write("NOTICE")
        z.write(bench / "scores.json", "scores.json")
        z.write(data / "data/audit.json", "audit.json")
        for key in METHODS:
            for ext in ("json", "safetensors"):
                z.write(WEIGHTS / f"{key}.{ext}")
        for name in ("SlimDemo.zip", "NoTemplate.zip"):
            if (data / name).exists():
                z.write(data / name, name)
        for i in range(len(report["rows"])):
            z.write(bench / f"{i}/ref.png", f"samples/{i}/ref.png")
            z.write(data / f"ref{i}.png", f"replay/ref{i}.png")
            for name in ("history.json", "skin.png"):
                z.write(data / f"old{i}" / name, f"replay/old{i}/{name}")
            for key in ("original", *METHODS):
                for name in [key + ".png", f"models/{key}.glb"] + [
                    f"renders/{key}/" + f for f in ("front.png", "back.png", "skin.blend")
                ]:
                    z.write(bench / str(i) / name, f"samples/{i}/{name}")
    target.with_suffix(".html").write_text(gallery(bench, report, embed=True), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("target", type=Path)
    opt = p.parse_args()
    pack(opt.data, opt.target)
