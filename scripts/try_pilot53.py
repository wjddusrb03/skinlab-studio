"""Opt-in post-review experiment on a single original image. The frozen reader is unchanged."""

import argparse
from pathlib import Path
from PIL import Image
from scripts.batch41 import evaluate, decode
from src.inference.atelier41 import identify
from src.inference.pilot53 import read_design
from src.inference.review import Reviewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    if opts.out.exists():
        parser.error("결과는 새 폴더에 저장하세요.")
    im = decode(opts.image.stat().st_size, opts.image.read_bytes)
    result = evaluate(im, Reviewer(), opts.out, reader=read_design)
    assert result["pixels"] == identify(Image.open(opts.out / "skin.png"))
    print(result["version"], result["pixels"])


if __name__ == "__main__":
    main()
