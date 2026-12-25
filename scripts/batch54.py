"""Run the experimental Skin Lab 5.4 reader on a folder or ZIP archive."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile
from PIL import Image
from scripts.batch41 import sources, decode, report
from src.inference.atelier41 import identify
from src.inference.atelier54 import export, inspect_design
from src.inference.auto54 import read_design
from src.inference.reference import prepare
from src.inference.review import Reviewer
from src.inference.studio import read_pair


def evaluate(image, reviewer, folder, *, reader=read_design):
    design, evidence = reader(image, reviewer)
    _, state = inspect_design(design, image, evidence)
    export(folder, design, state, image)
    ref = prepare(image)
    score = reviewer.score([read_pair(folder / "views")], "person", ref)[0]["reference"]
    ref.thumbnail((360, 480))
    ref.save(folder / "art.png")
    return dict(
        version=evidence.get("reader", design["version"]),
        schema=design["version"],
        clip=round(score, 5),
        framing=evidence["description"]["framing"],
        segmentation=evidence["segmentation"],
        beard=design["beard"],
        pixels=state["pixels"],
        inspection=state["stats"],
    )


def run(source, out):
    if source.is_dir() and out.resolve().is_relative_to(source.resolve()):
        raise ValueError("원화 폴더 외부에 새 결과 폴더를 지정하세요.")
    out.mkdir(parents=True, exist_ok=False)
    reviewer = None
    rows, seen = [], {}
    with (out / "progress.jsonl").open("x", encoding="utf8") as log:
        for i, (name, length, load) in enumerate(sources(source), 1):
            key = f"S{i:03d}"
            row = dict(id=key, source=name)
            try:
                image = decode(length, load)
                digest = identify(image)
                row["image"] = digest
                if digest in seen:
                    row.update(status="duplicate", message=f"{seen[digest]} 원화와 픽셀 일치")
                else:
                    if reviewer is None:
                        reviewer = Reviewer()
                    result = evaluate(image, reviewer, out / key)
                    row.update(status="ok", **result)
                    seen[digest] = key
            except (
                ValueError,
                OSError,
                BadZipFile,
                Image.DecompressionBombError,
                RuntimeError,
            ) as exc:
                row.update(status="error", message=str(exc))
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(key, row["status"], flush=True)
    if not rows:
        raise ValueError("PNG, JPEG, WEBP 원화가 없습니다.")
    return report(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = run(args.source, args.output)
    print(summary["counts"])
    if summary["counts"].get("error"):
        raise SystemExit(1)
