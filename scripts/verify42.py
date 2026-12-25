"""Verify a saved collection offline and optionally compare a fresh batch."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from src.inference.atelier41 import VIEWS, identify
from src.inference.tailoring import build, check_skin


def verify(root, batch=None):
    """Replay actual designs and check files, without model loading or network access."""
    rows = json.loads((root / "validation.json").read_bytes())
    if not rows:
        raise ValueError("검증할 결과가 없습니다.")
    with ZipFile(root / f"Classic_{len(rows)}.zip") as archive:
        for i, (key, row) in enumerate(rows.items(), 1):
            if key != f"S{i:03d}":
                raise ValueError("검증 순서가 다릅니다.")
            name = f"{key}.png"
            png = root / "skins" / name
            design = json.loads((root / "designs" / f"{key}.json").read_bytes())
            review = json.loads((root / "reviews" / f"{key}.json").read_bytes())
            raw = png.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"] or raw != archive.read(name):
                raise ValueError(f"{key} PNG 또는 ZIP 불일치")
            with Image.open(png) as image:
                if (
                    image.mode != "RGBA"
                    or image.size != (64, 64)
                    or check_skin(image, design) != row["stats"]
                    or identify(image) != row["pixels"]
                    or review["pixels"] != row["pixels"]
                    or review["design"] != design
                    or build(design).tobytes() != image.tobytes()
                ):
                    raise ValueError(f"{key} 스킨 검증 실패")
            for side in VIEWS:
                path = root / "views" / key / f"{side}.png"
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["views"][side]:
                    raise ValueError(f"{key} {side} 렌더 불일치")
                with Image.open(path) as render:
                    bounds = render.getchannel("A").getbbox()
                    if render.size != (360, 480) or not bounds or bounds[3] - bounds[1] < 300:
                        raise ValueError(f"{key} {side} 렌더 문제")
            if batch is not None:
                with Image.open(batch / key / "skin.png") as fresh:
                    if identify(fresh) != row["pixels"]:
                        raise ValueError(f"{key} 새 원화 생성본과 픽셀이 다릅니다.")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch", type=Path)
    args = parser.parse_args()
    count = verify(args.root, args.batch)
    print(f"스킨 {count}개와 렌더 {count * 4}장 검증 완료")
