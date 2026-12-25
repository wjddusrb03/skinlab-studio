"""Build, check and package a paired four-view comparison from a reviewed set."""

import argparse
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.blueprint import build
from src.inference.finish import audit
from src.inference.feature_plan import digest
from src.inference.studio import blender_job, read_pair
import numpy as np

VIEWS = ("front", "back", "left", "right")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/briefs40.json"


def read(path):
    return json.loads(path.read_bytes())


def encode(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render(folder, source, briefs):
    """Create fresh models and Blender render directories for both arms of the comparison."""
    folder.mkdir(parents=True, exist_ok=False)
    for group in ("prev", "confirm"):
        dest = folder / group
        models = dest / "models"
        models.mkdir(parents=True)
        for item in briefs:
            code = item["code"]
            k = code.lower()
            with Image.open(source / "reference" / (code + ".png")) as ref:
                ref.save(dest / (k + "_ref.png"))
            if group == "confirm":
                img = build(item["design"])
            else:
                img = Image.open(source / "baseline" / (code + ".png")).convert("RGBA")
            img.save(dest / (k + ".png"))
            (models / (k + ".glb")).write_bytes(export_glb(img))
        blender_job(models, dest / "renders", batch=True, four_views=True)
    from src.inference.reference import prepare
    from src.inference.review import Reviewer

    rev = Reviewer()
    scores = {}
    labels = ("prev", "confirm")
    for item in briefs:
        k = item["code"].lower()
        ref = prepare(Image.open(folder / "prev" / (k + "_ref.png")))
        pairs = [read_pair(folder / name / "renders" / k) for name in labels]
        rows = rev.score(pairs, "person", ref)
        scores[k] = {name: row["reference"] for name, row in zip(labels, rows, strict=True)}
    (folder / "confirm_scores.json").write_text(json.dumps(scores, indent=2), "utf8")


def validate_png(data):
    with Image.open(io.BytesIO(data)) as img:
        stats = audit(img)
        if img.format != "PNG" or any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
            raise ValueError(f"Invalid texture {stats}")
        return digest(np.asarray(img.convert("RGBA")))


def package(folder, output, briefs):
    decisions = read(folder / "verdict.json")
    scores = read(folder / "confirm_scores.json")
    meta = {}
    items = []
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for entry in briefs:
        code = entry["code"]
        k = code.lower()
        vote = decisions[k]
        if vote["choice"] not in ("a", "b"):
            raise ValueError("Review each case first")
        ref = folder / "prev" / (k + "_ref.png")
        files[f"reference/{code}.png"] = ref.read_bytes()
        item = dict(
            code=code,
            name=entry["name"],
            features=entry["features"],
            art=encode(ref),
            choice=vote["choice"],
            note=vote["note"],
        )
        row = dict(vote, features=entry["features"], scores=scores[k], name=entry["name"])
        for letter, label, subfolder in [("a", "prev", "baseline"), ("b", "confirm", "4.0")]:
            src = folder / label
            raw = (src / (k + ".png")).read_bytes()
            sha = validate_png(raw)
            if letter == "b" and sha != digest(np.asarray(build(entry["design"]))):
                raise ValueError("Outdated PNG " + code)
            if vote.get(letter + "_sha") != sha:
                raise ValueError("The reviewed skin changed " + code)
            files[f"{subfolder}/{code}.png"] = raw
            views = []
            for side in VIEWS:
                p = src / "renders" / k / (side + ".png")
                with Image.open(p) as im:
                    if im.size != (360, 480) or not im.convert("RGBA").getchannel("A").getbbox():
                        raise ValueError(f"Check render {p}")
                views.append(encode(p))
            item[letter] = dict(
                png=base64.b64encode(raw).decode("ascii"), score=scores[k][label], views=views
            )
        items.append(item)
        meta[k] = row
    files["review.json"] = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf8")
    files["README_KO.txt"] = (
        """Skin Lab 4.0 · 64 × 64 Classic
4.0 폴더의 PNG가 원화에서 다시 설계한 스킨입니다. baseline은 3.8에서 변경을 보류한 비교용 기준본입니다.
reference는 창작 원화, review.json은 스킨별 AI 검토 의견과 CLIP 유사도입니다. 뒷면과 옆면은 추정했습니다.
평가에서 a는 기준본, b는 4.0, tie는 차이 없음입니다. 투표는 AI가 했습니다.
같은 PC에서 Codex로 이어갈 때는 기존 skin-v2 폴더를 열고 SKINLAB_HANDOFF.md를 읽도록 요청하세요.
이 묶음은 실험 자료입니다. Git 소스와 모델 가중치는 별도로 유지합니다.
"""
    ).encode("utf-8-sig")
    template = (ROOT / "scripts/review40.html").read_text("utf8")
    payload = json.dumps({"items": items}, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = template.replace("__PAYLOAD__", payload)
    dest = output / "SkinLab_4_0_Skins.zip"
    with ZipFile(dest, "x", ZIP_DEFLATED) as bundle:
        for filename, content in files.items():
            bundle.writestr(filename, content)
    with ZipFile(dest) as bundle:
        if bundle.testzip() or any(bundle.read(n) != b for n, b in files.items()):
            raise IOError("Bundle verification failed")
    with (output / "SkinLab_4_0.html").open("x", encoding="utf8") as f:
        f.write(html)
    print(f"{len(items)} pairs, {len(items) * 8} views, {len(files)} ZIP entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--render-from", type=Path, help="Extracted reference and baseline folders")
    args.add_argument("--package-to", type=Path, help="Read verdict.json and build a new package")
    ns = parser.parse_args()
    briefs = read(SOURCE)
    if ns.render_from:
        render(ns.folder, ns.render_from, briefs)
    else:
        package(ns.folder, ns.package_to, briefs)


if __name__ == "__main__":
    main()
