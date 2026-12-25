"""Build a portable review of the fixed-base 3.7 experiment, using local render files."""

import base64
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from scripts.collection36 import LABELS
from src.inference.retouch import region_mask, validate_skin

NAMES = [
    "올리브 재킷",
    "노란 재킷",
    "동그란 안경",
    "선글라스",
    "빨간 후드",
    "청록 후디",
    "긴 목도리",
    "주황 목폴라",
    "남색 치마",
    "붉은 치마",
    "검은 바지",
    "와이드 팬츠",
]
# These notes describe the observed runs. The recognition pipeline never reads them.
NOTES = [
    "바지로 읽었던 하의를 흰 치마와 어두운 스타킹으로 고쳤어요. 기존 금색 테두리 정보와 결합돼 치맛단이 생겼어요.",
    "긴 겉옷과 흰 원피스의 경계가 모호해 하의 판독을 보류했어요. 기존 스킨과 같아요.",
    "검은 바지를 유지했어요. 옷깃과 사선 끈은 이번 판독 대상에 포함되지 않아요.",
    "접어 둔 빨간 후드를 여전히 목도리로 읽어요. 두 자동 결과가 같고, 검토한 설명을 적용한 참고본에서만 후드가 보여요.",
    "검은 바지로 잘못 읽던 하의를 남색 치마와 어두운 스타킹으로 고쳤어요. 단추 배열은 그대로예요.",
    "확대 판독에서는 선글라스라고 답했어요. 양쪽 눈을 가로지르는 띠가 확인돼 눈가리개로 바꿨어요. 정수리의 밝기도 확인해 흰 머리로 고쳤어요.",
    "검은 천이 양쪽 눈 위로 이어져 눈가리개로 읽었어요.",
    "남색 천을 찾아냈지만 현재 그리기 규칙은 눈가리개를 짙은 회색으로 그려요. 유사도는 오히려 낮아졌어요.",
    "투명한 렌즈의 안경을 눈가리개로 바꾸지 않았어요.",
    "두 렌즈가 분리된 선글라스를 유지했어요.",
    "원래도 후디로 읽었지만, 후드의 붉은색을 찾아 반영했어요. 기존 규칙상 소매 끝에도 같은 색이 들어가요. 전신을 상반신으로 인식한 문제는 남았어요.",
    "후드를 양쪽에서 확인했어요. 기존 설명에 이미 있던 청록 후디를 유지했어요.",
    "길게 늘어지는 목도리여서 후드를 새로 그리지 않았어요.",
    "목폴라에 후드를 추가하지 않았어요. 전신을 상반신으로 읽은 오류는 남았어요.",
    "색만 읽었던 하의를 치마와 어두운 스타킹으로 구분했어요.",
    "기존 판독부터 붉은 치마로 인식했어요.",
    "검은 바지를 치마로 바꾸지 않았어요.",
    "넓은 바지를 유지했어요. 기존의 자동 판독이 턱에 없는 수염을 추가해, 얼굴을 별도로 비교한 뒤 수염을 제외했어요.",
]


def read(path):
    return json.loads(path.read_bytes())


def asset(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build(root=Path("eval/lab37"), output=Path("..")):
    scores = read(root / "compare/scores.json")
    data = {"items": [], "renders": {}}
    codes = [f"{i:02d}" for i in range(1, 7)] + [f"x{i:02d}" for i in range(1, 13)]
    names = LABELS["anime"] + NAMES
    with ZipFile(output / "SkinLab_3_7_Originals.zip", "w", ZIP_DEFLATED) as bundle:
        for code, name, note in zip(codes, names, NOTES, strict=True):
            folder = root / code
            scene = scores[code]
            dev = code.startswith("x")
            reference = (
                root / "dev" / (code + ".png")
                if dev
                else root.parent / "lab36" / code / "thumb.png"
            )
            report = read(folder / "auto.json")
            changes = np.any(
                np.asarray(Image.open(folder / "old.png"))
                != np.asarray(Image.open(folder / "new.png")),
                axis=2,
            )
            counts = {
                key: int((changes & region_mask(key)).sum()) for key in ("head", "coat", "legs")
            }
            if (
                int(changes.sum()) != scene["new"]["pixels"]
                or sum(v > 0 for v in counts.values()) > 1
                or int(changes.sum()) != sum(counts.values())
            ):
                raise ValueError(f"Unexpected change outside a single body region in {code}")
            rows = {}
            for k, entry in scene.items():
                digest = entry["id"]
                rows[k] = dict(id=digest, score=entry["score"])
                if digest not in data["renders"]:
                    path = root / "compare/renders" / digest
                    data["renders"][digest] = [
                        asset(path / (side + ".png")) for side in ("front", "back")
                    ]
                if dev:
                    png = folder / (k + ".png")
                    validate_skin(Image.open(png), "classic")
                    bundle.write(
                        png, ("3.7" if k == "new" else "3.6") + "/" + code + "_classic.png"
                    )
            if dev:
                bundle.write(folder / "auto.json", "analysis/" + code + ".json")
                bundle.write(reference, "inputs/" + code + ".png")
            data["items"].append(
                dict(
                    code=code,
                    name=name,
                    note=note,
                    art=asset(reference),
                    versions=rows,
                    changes=counts,
                    audit=report,
                    dev=dev,
                )
            )
        bundle.writestr(
            "README_KO.txt",
            "Skin Lab 3.7 개발용 원화 12장과 고정 기초 스킨 비교 결과\n"
            "3.7 폴더에서 PNG를 선택하면 됩니다. 모두 Classic 64×64입니다.\n"
            "3.6 폴더는 이전 자동 결과, inputs는 이번 실험용 창작 원화, analysis는 판독 기록입니다.\n"
            "전체 판독에서 x05와 x08은 상반신으로 잘못 분류됐습니다. 뒷면은 추정한 모습입니다.\n"
            "두 버전은 각 그림마다 같은 기초 스킨에 서로 다른 원화 설명을 반영했습니다.\n",
        )
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    (output / "SkinLab_3_7.html").write_text(
        page.replace("/*DATA*/null", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
