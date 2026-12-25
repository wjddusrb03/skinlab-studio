"""Local background removal and Classic skin generation, single file or batch."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
from PIL import Image

from scripts.batch41 import decode, sources, supported
from scripts.try_pilot64 import generate as classic
from src.inference.atelier41 import VIEWS, identify
from src.inference.cutout65 import MODES, extract
from src.inference.finish import audit
from src.inference.review import Reviewer


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def generate(image, folder, reviewer=None, *, mode="auto", only=False):
    """Publish only complete directories. All readers share the same original identity."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError("새 결과 폴더를 지정하세요.")
    renderer = classic
    if mode in ("detail", "kit", "plus", "full"):
        from scripts.detail66 import generate as renderer
        from src.inference.matte66 import extract as precise

        cut, meta = precise(image)
        if mode in ("kit", "plus", "full"):
            from functools import partial

            renderer = partial(
                renderer, kit=True, combined=mode in ("plus", "full"), focused=mode == "full"
            )
            meta = dict(meta, mode=mode)
    elif mode == "clean":
        from src.inference.refine65 import extract as refine

        cut, meta = refine(image)
        meta = dict(meta, mode=mode)
    else:
        cut, meta = extract(image, mode)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        work = Path(temp) / "output"
        record = {"cutout": meta}
        files = ["cutout.png", "review.json"]
        if only:
            work.mkdir()
        else:
            if reviewer is None:
                reviewer = Reviewer()
            record = renderer(cut, work, reviewer)
            if record["reference"] != meta["output"]:
                raise ValueError("분리한 원화와 스킨 입력이 다릅니다.")
            with Image.open(work / "skin.png") as im:
                stats = audit(im)
                if identify(im) != record["pixels"] or any(
                    stats[k] for k in ("unused", "base_gaps", "partial_outer")
                ):
                    raise ValueError("스킨 픽셀 또는 UV를 확인하세요.")
            record.update(cutout=meta, uv=stats)
            files += ["skin.png", "skin.glb", *["views/" + v + ".png" for v in VIEWS]]
        cut.save(work / "cutout.png")
        save_json(work / "review.json", record)
        with ZipFile(work / "result.zip", "w", ZIP_DEFLATED) as bundle:
            for name in files:
                bundle.write(work / name, name)
        work.rename(folder)
    return record


def run(source, out, *, mode="auto", only=False):
    if source.is_file() and supported(source.name):
        image = decode(source.stat().st_size, source.read_bytes)
        result = generate(image, out, mode=mode, only=only)
        print(result["cutout"])
        return 0
    if not source.exists() or (source.is_dir() and out.resolve().is_relative_to(source.resolve())):
        raise ValueError("입력 폴더 밖의 새 결과 폴더를 지정하세요.")
    out.mkdir(parents=True, exist_ok=False)
    rows, seen = [], {}
    reviewer = None
    with (
        (out / "progress.jsonl").open("x", encoding="utf8") as log,
        ZipFile(out / ("cutouts.zip" if only else "skins.zip"), "x", ZIP_DEFLATED) as package,
    ):
        for i, (name, size, load) in enumerate(sources(source), 1):
            key = f"S{i:03}"
            row = dict(id=key, source=name)
            try:
                image = decode(size, load)
                ref = identify(image)
                if ref in seen:
                    row.update(status="duplicate", same_as=seen[ref])
                else:
                    if not only and reviewer is None:
                        reviewer = Reviewer()
                    record = generate(image, out / key, reviewer, mode=mode, only=only)
                    package.write(out / key / ("cutout.png" if only else "skin.png"), key + ".png")
                    seen[ref] = key
                    row.update(status="ok", cutout=record["cutout"], pixels=record.get("pixels"))
            except (
                ValueError,
                OSError,
                RuntimeError,
                BadZipFile,
                Image.DecompressionBombError,
            ) as exc:
                row.update(status="error", message=str(exc))
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(key, row["status"], row.get("message", ""), flush=True)
    if not rows:
        raise ValueError("읽을 수 있는 원화 파일이 없습니다.")
    save_json(out / "report.json", rows)
    return int(any(row["status"] == "error" for row in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--mode", choices=(*MODES, "clean", "detail", "kit", "plus", "full"), default="auto"
    )
    p.add_argument(
        "--only", action="store_true", help="Save the cutout only, without Blender or the captioner"
    )
    args = p.parse_args()
    raise SystemExit(run(args.source, args.output, mode=args.mode, only=args.only))
