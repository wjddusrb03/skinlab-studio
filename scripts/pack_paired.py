"""Build the local visual comparison and package only explicit outputs."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.benchmark_paired import DISPLAY, DEFAULTS, SEEDS
from src.models.paired_lora import MODEL_PATH

USAGE = """Skin Lab 2.7

index.html을 브라우저에서 여세요. 인터넷 연결이 필요하지 않습니다.
완성본 비교에서 원하는 스킨을 고르고 결과를 공개하면 게임용 PNG를 받을 수 있습니다.
기존 추천은 도안을 후보에 포함합니다. 신규 원본, 신규 복원, 신규 변형은 도안 없는 같은 스킨에서 출발합니다.
생성 모델만 직접 비교하려면 같은 시드 42 또는 43을 선택하세요. 두 조건 모두 도안과 정면 보정을 껐습니다.
결과 텍스트 복사 또는 선택 기록 저장으로 장면별 기록을 남길 수 있습니다. 자동 전송하지 않습니다.

samples/1~6의 previous는 기존 추천, paired는 신규 원본, restore는 신규 복원, texture는 신규 무늬 변형입니다.
PNG는 Classic입니다. 각 후보의 models와 renders 폴더에 GLB와 Blender 프로젝트가 있습니다.
matched에는 두 모델의 시드별 스킨과 앞뒤 렌더가 있습니다. scores.json의 index 0이 1번 원화입니다.
replay에는 고정한 자동 인식 정보와 원화가 있습니다. 재검사 결과는 별도 파일이며 본 비교 점수에 섞지 않았습니다.
Recheck.zip의 case1과 case4에는 옷과 신발 인식을 보완한 후 다시 생성한 스킨이 있습니다. 각 폴더의 index.html을 여세요.
SlimDemo.zip이 있는 경우 별도 폴더에 풀고 index.html을 여세요. Slim 팔의 완성본 3종을 확인할 수 있습니다.

이번 작업 폴더에는 모델이 설치되어 있습니다. 다른 환경에서 사용하려면 v2.7 소스와 기존 pa_v4 환경을 준비하고
checkpoints 폴더를 같은 위치로 복사하세요. 안내는 소스의 docs/legacy.md에 있습니다.
포함된 paired.safetensors는 특정 pa_v4 가중치에만 적용할 수 있는 추가 학습분입니다.
기존 SDXL, pa_v4, IP-Adapter, Blender 프로그램, 학습 데이터는 포함하지 않습니다.
학습에 사용한 두 데이터 세트는 메타데이터에 mit로 기재된 항목을 선별했습니다.
https://huggingface.co/datasets/summykai/minecraft-skins-captioned-900k
https://huggingface.co/datasets/neurlang/Minecraft-Skins-Captioned-1M
파일별 권리 확인은 별도로 필요합니다. 개인 실험용으로 사용하세요. 기반 모델 관련 고지는 NOTICE를 참고하세요.
"""


def png(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def item(atlas, folder, score):
    return dict(
        png=png(atlas),
        front=png(folder / "front.png"),
        back=png(folder / "back.png"),
        score=float(score),
    )


def gallery(data):
    bench = data / "benchmark"
    scores = (bench / "scores.json").read_bytes()
    report = json.loads(scores)
    if report["seeds"] != list(SEEDS):
        raise ValueError("Expected matched seeds 42 and 43")
    cases = []
    for i, row in enumerate(report["rows"]):
        root = bench / str(i)
        case = dict(ref=png(root / "ref.png"))
        for k in DISPLAY:
            case[k] = item(root / (k + ".png"), root / "renders" / k, row["scores"][k])
        for variant, prefix in zip(DEFAULTS, ("old", "new"), strict=True):
            src = data / "raw" / str(i) / variant
            for j, seed in enumerate(SEEDS):
                case[prefix + str(seed)] = item(
                    src / f"{j}.png", src / "scores" / "renders" / str(j), row[variant]["raw"][j]
                )
        cases.append(case)
    template = Path(__file__).with_name("paired_compare.html").read_text(encoding="utf-8")
    packed = dict(id=hashlib.sha256(scores).hexdigest()[:16], cases=cases)
    return template.replace("/*SKIN_DATA*/null", json.dumps(packed, allow_nan=False)), len(cases)


def pack(data, target):
    html, n = gallery(data)
    dest = target.with_suffix(".html")
    if dest.exists() or not n:
        raise ValueError("Expected a fresh target and at least one example")
    bench = data / "benchmark"
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("index.html", html)
        z.writestr("README_KO.txt", USAGE)
        z.write("NOTICE")
        z.write(bench / "scores.json", "scores.json")
        for path in (MODEL_PATH, MODEL_PATH.with_name("report.json")):
            z.write(path)
        for method in ("regression", "flow"):
            z.write(f"checkpoints/front_detail/{method}.safetensors")
        for name in ("SlimDemo.zip", "Recheck.zip", "recheck_scores.json"):
            if (data / name).is_file():
                z.write(data / name, name)
        for i in range(n):
            sample = bench / str(i)
            for name in (f"ref{i}.png", f"info{i}.json", f"fixed{i}.json"):
                if (data / name).is_file():
                    z.write(data / name, f"replay/{name}")
            for k in DISPLAY:
                names = [k + ".png", f"models/{k}.glb"] + [
                    f"renders/{k}/" + s for s in ("front.png", "back.png", "skin.blend")
                ]
                for name in names:
                    z.write(sample / name, f"samples/{i + 1}/{name}")
            for variant in DEFAULTS:
                root = data / "raw" / str(i) / variant
                for j, seed in enumerate(SEEDS):
                    folder = f"matched/{i + 1}/{variant}/{seed}"
                    z.write(root / f"{j}.png", folder + "/skin.png")
                    for side in ("front.png", "back.png"):
                        z.write(root / "scores" / "renders" / str(j) / side, folder + "/" + side)
    dest.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    pack(args.data, args.target)
