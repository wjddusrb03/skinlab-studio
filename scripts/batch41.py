"""Run Skin Lab with --collars (5.3), --cuffs (5.2), --arms (5.1), --tones (5.0), --visible (4.9), --sleeves (4.8), --edges (4.7), --regions (4.6), --garments (4.5), --layers (4.4), --reconcile (4.3), --focused (4.2) or 4.1."""

import argparse
import base64
import html
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from PIL import Image, ImageOps

from src.inference.atelier41 import VIEWS, identify
from src.inference.atelier53 import export, inspect_design
from src.inference.brief_read import read_design
from src.inference.reference import prepare
from src.inference.review import Reviewer
from src.inference.studio import read_pair

FORMATS = {".png", ".webp", ".jpg", ".jpeg"}


def supported(name):
    path = PurePosixPath(name.replace("\\", "/"))
    return path.suffix.lower() in FORMATS and not any(
        p.startswith(".") or p == "__MACOSX" for p in path.parts
    )


def sources(source):
    """Never extract archive paths or use original names as output paths."""
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            name = path.relative_to(source).as_posix()
            if path.is_file() and not path.is_symlink() and supported(name):
                yield name, path.stat().st_size, path.read_bytes
    else:
        with ZipFile(source) as archive:
            for entry in sorted(archive.infolist(), key=lambda e: e.filename):
                if not entry.is_dir() and supported(entry.filename):
                    yield entry.filename, entry.file_size, lambda e=entry: archive.read(e)


def decode(length, load):
    if length > 64 * 1024 * 1024:
        raise ValueError("64 MiB 초과")
    with Image.open(io.BytesIO(load()), formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 32_000_000 or getattr(im, "n_frames", 1) > 1:
            raise ValueError("32메가픽셀 이하의 정지 원화 한 장이 필요합니다.")
        return ImageOps.exif_transpose(im).convert("RGBA")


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


def png(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def report(out, rows):
    counts = Counter(row["status"] for row in rows)
    data = dict(counts=dict(counts), rows=rows)
    (out / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
    title = f"생성 {counts['ok']} · 중복 {counts['duplicate']} · 실패 {counts['error']}"
    with (
        (out / "review.html").open("x", encoding="utf8") as page,
        ZipFile(out / "skins.zip", "x", ZIP_DEFLATED) as archive,
    ):
        page.write(
            """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skin Lab · 일괄 검사</title><style>
body{font:16px/1.6 system-ui;color:#19352d;background:#f0f5f3;margin:3% auto;width:min(94%,1320px)}
article{border-radius:14px;background:white;padding:16px;margin:20px 0;overflow-wrap:anywhere}
figure{margin:0;text-align:center;min-width:137px}section{display:grid;grid-template-columns:repeat(5,1fr);overflow:auto}
img{display:block;width:100%;background:#edf2ef}figcaption{padding-top:4px}
a{color:#15634a;font-weight:700}small{color:#526760}</style>
<h1>Skin Lab · 일괄 검사</h1>"""
            + f"<b>{title}</b><p>Classic 64 × 64 · 좌우는 캐릭터 기준이며 옆과 뒤는 추정했습니다. "
            "CLIP은 앞뒤를 2 대 1로 반영한 참고치입니다. 생성 성공은 기술 검사를 통과했다는 뜻입니다.</p>"
        )
        for row in rows:
            key = row["id"]
            page.write(f"<article><b>{key}　{html.escape(row['source'])}</b>")
            if row["status"] != "ok":
                page.write("<p>" + html.escape(row["message"]) + "</p></article>")
                continue
            path = out / key
            skin = path / "skin.png"
            archive.write(skin, f"{key}.png")
            page.write(f'　<a download="{key}.png" href="{png(skin)}">PNG 저장</a><section>')
            files = [path / "art.png", *(path / "views" / f"{side}.png" for side in VIEWS)]
            for file, label in zip(files, ["원화", "앞", "뒤", "왼쪽", "오른쪽"], strict=True):
                page.write(
                    f'<figure><img loading="lazy" src="{png(file)}" alt="{label}">'
                    f"<figcaption>{label}</figcaption></figure>"
                )
            page.write(
                f"</section><small>Classic {row.get('version', '4.1')} · CLIP {row['clip']:.4f}"
            )
            if row["framing"] != "full":
                page.write(" · 전신 판독 확인 필요")
            if row["segmentation"] == "uncertain":
                page.write(" · 배경 분리 확인 필요")
            if row["beard"]:
                page.write(" · 수염 판독 확인 필요")
            page.write("</small></article>")
        page.write("</html>")
    return data


def run(
    source,
    out,
    *,
    focused=False,
    reconcile=False,
    layers=False,
    garments=False,
    regions=False,
    edges=False,
    sleeves=False,
    visible=False,
    tones=False,
    arms=False,
    cuffs=False,
    collars=False,
):
    options = {}
    if (
        sum(
            map(
                bool,
                (
                    focused,
                    reconcile,
                    layers,
                    garments,
                    regions,
                    edges,
                    sleeves,
                    visible,
                    tones,
                    arms,
                    cuffs,
                    collars,
                ),
            )
        )
        > 1
    ):
        raise ValueError("한 번에 하나의 판독 버전을 선택하세요.")
    if collars:
        from src.inference.auto53 import read_design as collar_reader

        options["reader"] = collar_reader
    elif cuffs:
        from src.inference.auto52 import read_design as cuffs_reader

        options["reader"] = cuffs_reader
    elif arms:
        from src.inference.auto51 import read_design as arms_reader

        options["reader"] = arms_reader
    elif tones:
        from src.inference.auto50 import read_design as tones_reader

        options["reader"] = tones_reader
    elif visible:
        from src.inference.auto49 import read_design as visible_reader

        options["reader"] = visible_reader
    elif sleeves:
        from src.inference.auto48 import read_design as sleeve_reader

        options["reader"] = sleeve_reader
    elif edges:
        from src.inference.auto47 import read_design as edge_reader

        options["reader"] = edge_reader
    elif regions:
        from src.inference.auto46 import read_design as regional_reader

        options["reader"] = regional_reader
    elif garments:
        from src.inference.auto45 import read_design as garment_reader

        options["reader"] = garment_reader
    elif layers:
        from src.inference.auto44 import read_design as layered_reader

        options["reader"] = layered_reader
    elif reconcile:
        from src.inference.auto43 import read_design as current_reader

        options["reader"] = current_reader
    elif focused:
        from src.inference.auto42 import read_design as focused_reader

        options["reader"] = focused_reader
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
                    result = evaluate(image, reviewer, out / key, **options)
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--focused", action="store_true", help="4.2 세부 판독과 도안 사용")
    group.add_argument("--reconcile", action="store_true", help="4.3 의상 및 색상 교차 확인")
    group.add_argument(
        "--layers", action="store_true", help="4.4 겉옷, 머리 장식, 소매 및 넥타이 확인"
    )
    group.add_argument("--garments", action="store_true", help="4.5 넥타이·소매·치마 재확인")
    group.add_argument("--regions", action="store_true", help="4.6 목·양팔·겉옷·안쪽 옷 분리 판독")
    group.add_argument(
        "--edges", action="store_true", help="4.7 소매와 목 장식 교차 확인 및 밑단과 묶음 머리 표현"
    )
    group.add_argument(
        "--sleeves", action="store_true", help="4.8 소매 길이와 리본 분리 및 안경 재확인"
    )
    group.add_argument(
        "--visible", action="store_true", help="4.9 상반신 소매·목 장식 및 겉옷 배색 확인"
    )
    group.add_argument(
        "--collars", action="store_true", help="5.3 리본·나비넥타이와 민소매·장갑 확인"
    )
    group.add_argument("--cuffs", action="store_true", help="5.2 옷깃 리본·접은 소매와 장갑 판독")
    group.add_argument("--arms", action="store_true", help="5.1 팔 노출과 소매·가슴 패치 확인")
    group.add_argument("--tones", action="store_true", help="5.0 머리색·안대·넥타이 색 확인")
    args = parser.parse_args()
    summary = run(
        args.source,
        args.output,
        focused=args.focused,
        reconcile=args.reconcile,
        layers=args.layers,
        garments=args.garments,
        regions=args.regions,
        edges=args.edges,
        sleeves=args.sleeves,
        visible=args.visible,
        tones=args.tones,
        arms=args.arms,
        cuffs=args.cuffs,
        collars=args.collars,
    )
    print(summary["counts"])
    if summary["counts"].get("error"):
        raise SystemExit(1)
