"""Package the 3.6 regression set and official-illustration tests from local evaluation files."""

import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

from src.inference.retouch import validate_skin

LABELS = {
    "anime": ["프리렌", "페른", "슈타르크", "이타도리 유지", "쿠기사키 노바라", "고죠 사토루"],
    "reference": [
        "민트 스트라이프",
        "레몬 후드",
        "라일락 베레모",
        "레드 바시티",
        "포레스트 코트",
        "네이비 조끼",
    ],
    "confirmed": [
        "청록 카디건",
        "오렌지 조끼",
        "바이올렛 점퍼",
        "줄무늬 니트",
        "노란 목도리",
        "레드 후드",
    ],
}
NOTES = [
    "양 갈래 머리와 붉은 귀걸이, 금색 장식과 검은 스타킹을 반영했어요. 귀의 돌출은 생략했어요.",
    "긴 머리를 등까지 늘리고 검은 코트 사이로 흰 드레스가 보이게 했어요.",
    "붉은 재킷에 흰 깃과 허리띠, 어깨에서 내려오는 사선 끈을 더했어요.",
    "분홍색 머리 아래의 짧은 머리와 붉은 후드, 소매 끝을 구분했어요.",
    "바지로 인식한 부분을 주름치마와 스타킹으로 고치고 금색 단추를 한 줄로 배치했어요.",
    "첫 인식이 실패해 다시 읽었어요. 보라색으로 잡힌 머리를 흰색으로 고치고 안대와 높은 옷깃을 더했어요.",
]
TITLES = [
    "공식 그림으로 만든 여섯 스킨",
    "턱과 볼에 생긴 선 비교",
    "내 확정본의 얼굴만 수정한 사본",
]
INTRO = [
    "왼쪽부터 공식 그림, 자동 생성본, 특징 보완본입니다. 보완본은 그림을 직접 확인해 설명과 표현 규칙을 다듬었어요.",
    "3.5에서 턱 한 줄과 양 볼을 일괄적으로 어둡게 칠하던 효과를 없앴어요. 눈, 입, 머리카락, 옷은 그대로예요.",
    "이전 파일은 그대로 보관했어요. 04의 실제 수염은 유지하고 06의 턱수염도 남겼어요.",
]
LINKS = [
    "https://frieren-anime.jp/character/chara_group1/1-" + k + "/" for k in ("1", "5", "6")
] + ["https://jujutsukaisen.jp/character/shibuyajihen.php"] * 3


def encode(path):
    return base64.b64encode(path.read_bytes()).decode()


def views(folder):
    return {k: encode(folder / (k + ".png")) for k in ["front", "back"]}


def build(base=Path("eval"), output=Path("..")):
    root = base / "lab36"
    log = json.loads((root / "diff.json").read_bytes())
    groups = {}
    with ZipFile(output / "SkinLab_3_6_Skins.zip", "w", ZIP_DEFLATED) as full:
        for n, (key, names) in enumerate(LABELS.items()):
            group = key.capitalize()
            items = []
            bundle = io.BytesIO()
            with ZipFile(bundle, "w", ZIP_DEFLATED) as batch:
                for i, name in enumerate(names):
                    code = f"{i + 1:02d}"
                    if n == 0:
                        src = root / code / "refined.png"
                        left = root / "initial" / "renders" / code
                        right = root / "refined2" / "renders" / code
                        other = dict(
                            art=encode(root / code / "thumb.png"),
                            note=NOTES[i],
                            url=LINKS[i],
                            label="장송의 프리렌" if i < 3 else "주술회전",
                        )
                    else:
                        src = root / group / (code + ".png")
                        left = (
                            base
                            / ("lab35" if n == 1 else "lab34")
                            / code
                            / "renders"
                            / ("signature" if n == 1 else "chosen")
                        )
                        right = root / group / "renders" / code
                        count = log[group + code]["count"]
                        note = "피부색을 턱까지 자연스럽게 이었어요."
                        if n == 2 and i == 3:
                            note = "원화에 있는 수염을 그대로 뒀어요. 두 PNG는 동일합니다."
                        if n == 2 and i == 5:
                            note = "안경과 턱수염을 유지하고 양옆의 음영만 줄였어요."
                        if n == 1 and i == 5:
                            note = "3.5에 없던 수염은 추가하지 않았어요. 안경은 그대로예요."
                        other = dict(
                            count=count, note=note, label="3.5 예제" if n == 1 else "기존 선택"
                        )
                    filename = f"{group}_{code}_Classic.png"
                    validate_skin(Image.open(src), "classic")
                    items.append(
                        dict(
                            id=code,
                            name=name,
                            filename=filename,
                            png=encode(src),
                            before=views(left),
                            after=views(right),
                            **other,
                        )
                    )
                    batch.write(src, filename)
                    full.write(src, group + "/" + filename)
            groups[key] = dict(
                title=TITLES[n],
                intro=INTRO[n],
                items=items,
                zip=base64.b64encode(bundle.getvalue()).decode(),
            )
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    data = json.dumps(groups, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    (output / "SkinLab_3_6.html").write_text(page.replace("/*DATA*/null", data), encoding="utf8")


if __name__ == "__main__":
    build()
