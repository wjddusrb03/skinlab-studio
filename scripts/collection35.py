"""Bundle a frozen gallery and the original game PNGs without re-encoding any downloads."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from scripts.skin_studio import encode, geometry
from src.inference.retouch import validate_skin

NAMES = {
    "New": [
        "민트 스트라이프",
        "레몬 후드",
        "라일락 베레모",
        "레드 바시티",
        "포레스트 코트",
        "네이비 조끼",
    ],
    "Confirmed": [
        "청록 카디건",
        "오렌지 조끼",
        "바이올렛 점퍼",
        "줄무늬 니트",
        "노란 목도리",
        "레드 후드",
    ],
}
NOTES = [
    "민트색 머리와 니트의 파란 띠를 다시 읽었어요.",
    "노란 후드와 카고 바지는 첫 결과를 유지했어요.",
    "모자와 머리, 치마와 양말의 색을 구분했어요.",
    "이마 위쪽에서 밝은 금발을 찾았어요.",
    "바지 색을 구분했어요. 금색 단추는 빠졌어요.",
    "첫 결과를 유지했어요. 턱수염은 표현하지 못했어요.",
]


def pack(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG":
            raise ValueError("Expected PNG")
        rgba = image.convert("RGBA")
        validate_skin(rgba, "classic")
        return dict(raw=encode(rgba.tobytes()), png=encode(data))


def bundle(old, new, output):
    old, new, output = map(Path, (old, new, output))
    ledger = json.loads((new / "confirmed.json").read_bytes())
    if len(ledger) != 6:
        raise ValueError("Expected six confirmed skins")
    payload = {"model": geometry("classic"), "sets": {}}
    files = {}
    for group, labels in NAMES.items():
        frozen = group == "Confirmed"
        items = []
        batch = io.BytesIO()
        with ZipFile(batch, "w", ZIP_DEFLATED) as archive:
            for n, name in enumerate(labels, 1):
                folder = (old if frozen else new) / f"{n:02d}"
                source = folder / ("chosen.png" if frozen else "signature.png")
                data = source.read_bytes()
                filename = f"Skin_{n:02d}_Classic.png"
                if frozen:
                    row = ledger[n - 1]
                    if row["file"] != filename or hashlib.sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError(f"Confirmed PNG mismatch at {n}")
                files[f"{group}/{filename}"] = data
                archive.writestr(filename, data)
                item = dict(
                    name=name,
                    file=filename,
                    ref=encode((folder / "ref.png").read_bytes()),
                    skin=pack(data),
                )
                if not frozen:
                    item["before"] = pack((folder / "first.png").read_bytes())
                    item["note"] = NOTES[n - 1]
                items.append(item)
        payload["sets"][group] = dict(items=items, archive=encode(batch.getvalue()))
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    editor = Path(__file__).with_name("skin_studio.html").read_text(encoding="utf-8")
    raster = editor[editor.index("function render(raw,") : editor.index("const $=id=>")]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        template.replace("/*RENDER*/", raster).replace("/*BUNDLE*/null", encoded), encoding="utf-8"
    )
    with ZipFile(output.with_name(output.stem + "_Skins.zip"), "w", ZIP_DEFLATED) as archive:
        for path, data in files.items():
            archive.writestr(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    bundle(**vars(parser.parse_args()))
