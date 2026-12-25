"""Validate a reviewed 4.1 run, its blinded render maps and the offline comparison."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

from scripts.collection40 import ROOT, VIEWS, read, validate_png
from src.inference.brief_read import to_design
from src.inference.reference import prepare
from src.inference.attribute_read import fingerprint
from src.inference.tailoring import build, check_skin

RENDERERS = {"prev": "baseline", "fourth": "draft", "fine2": "4.1"}
CRITERIA = ("fidelity", "finish")


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def ballot_rows(folder, stage, cases):
    directory = folder / stage
    mapping, votes = (read(directory / name) for name in ("key.json", "votes.json"))
    records = {key: [] for key in cases}
    if set(mapping) != set(votes) or len(mapping) != 3:
        raise ValueError("Missing independent votes")
    for judge, items in mapping.items():
        if len(items) != len(cases) or {i["key"] for i in items} != set(cases):
            raise ValueError("Incomplete review")
        for i, row in enumerate(items):
            k = row["key"]
            blind = directory / judge / str(i + 1)
            choices = "ABC" if stage == "jury_detail" else "AB"
            sources = {"prev", "fourth", "fine2"} if len(choices) == 3 else {"prev", "fourth"}
            if {row[x] for x in choices} != sources:
                raise ValueError("Missing candidate")
            for letter in choices:
                for side in VIEWS:
                    name = f"{letter}_{side}.png"
                    png = (folder / row[letter] / "renders" / k / (side + ".png")).read_bytes()
                    if (
                        row["hash"][name] != hashlib.sha256(png).hexdigest()
                        or (blind / name).read_bytes() != png
                    ):
                        raise ValueError("Candidate changed after blind review")
            if (blind / "art.png").read_bytes() != (
                folder / "reference" / (k + ".png")
            ).read_bytes():
                raise ValueError("Reference changed")
            result = {"reviewer": judge}
            for criterion in CRITERIA:
                order = votes[judge][criterion][i]
                if len(choices) == 2 and order in ("A", "B"):
                    order += "B" if order == "A" else "A"
                if sorted(order) != list(choices):
                    raise ValueError("Invalid ballot")
                result[criterion] = [RENDERERS[row[x]] for x in order]
            records[k].append(result)
    return records


def compare(ratings, new, old):
    return {
        key: sum(row[key].index(new) < row[key].index(old) for row in ratings) for key in CRITERIA
    }


def page(items):
    # Share the keyboard, zoom, four-camera and local PNG controls with the 4.0 viewer.
    html = (ROOT / "scripts/review40.html").read_text("utf8")
    start = html.index("<p>", html.index('id="method"'))
    end = html.index("</details>", start)
    html = (
        html[:start]
        + """<p>새로 그린 네 원화를 두 자동 생성기에 각각 입력했습니다. 기준본은 3.7 판독과 3.8의 전체 보완을 사용했습니다. 4.1은 원화의 색과 형태를 읽어 Classic 스킨을 그립니다. 등과 옆은 정면에서 추정했습니다.</p>
      <p>독립 AI 세 명이 버전과 점수를 가린 네 방향 렌더로 완성도를 먼저, 원화를 본 뒤 재현도를 평가했습니다. 부위를 보완한 세 작품은 다른 심사자 세 명이 기준본과 두 후보를 재평가했습니다. 별도 로컬 7B 모델은 재현도 한 건만 우세로 보고 세 건은 동률로 봤습니다. 사람의 평가는 없었습니다.</p>
    """
        + html[end:]
    )
    html = html.replace("4.0 실험작", "4.1 자동 생성").replace("4.0", "4.1")
    data = json.dumps(dict(items=items), ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return html.replace("__PAYLOAD__", data)


def package(folder, out):
    notes = read(folder / "notes.json")
    scores = read(folder / "scores.json")
    preliminary = ballot_rows(folder, "jury_fourth", notes)
    changed = {
        k
        for k in notes
        if (folder / "fourth" / (k + ".png")).read_bytes()
        != (folder / "fine2" / (k + ".png")).read_bytes()
    }
    final = ballot_rows(folder, "jury_detail", changed)
    items, report, files = [], {}, {}
    for k, note in notes.items():
        filename = k + ".png"
        art = folder / "reference" / filename
        analysis = read(folder / "auto" / k / "analysis.json")
        with Image.open(art) as ref:
            prepared = prepare(ref)
        if analysis["image"] != fingerprint(prepared):
            raise ValueError("Reference mismatch")
        design = to_design(prepared, analysis["description"], analysis)
        skin = build(design)
        stats = check_skin(skin, design)
        with Image.open(folder / "fourth" / filename) as draft:
            if build(dict(design, finish=False)).tobytes() != draft.tobytes():
                raise ValueError("First pass cannot be reproduced")
        local = read(folder / "blind5" / (k + ".json"))
        raw = [(folder / g / filename).read_bytes() for g in ("prev", "fine2")]
        if [hashlib.sha256(d).hexdigest() for d in raw] != local["png_sha256"]:
            raise ValueError("Stale local evaluation")
        votes = (
            compare(final[k], "4.1", "baseline")
            if k in changed
            else compare(preliminary[k], "draft", "baseline")
        )
        choice = "b" if votes["fidelity"] >= 2 and votes["finish"] >= 2 else "a"
        item = dict(code=k, art=encoded(art.read_bytes()), choice=choice, **note)
        item["note"] = (
            f"기준본보다 4.1을 선호한 AI 심사자　재현도 {votes['fidelity']}/3 · 단독 완성도 {votes['finish']}/3\n"
            + note["note"]
        )
        hashes = {}
        for stage, label in RENDERERS.items():
            path = folder / stage
            data = (path / filename).read_bytes()
            hashes[label] = validate_png(data)
            files[f"{label}/{filename}"] = data
            if stage == "fine2" and hashes[label] != hashlib.sha256(skin.tobytes()).hexdigest():
                raise ValueError("Final render and design disagree")
            views = []
            for side in VIEWS:
                p = path / "renders" / k / (side + ".png")
                with Image.open(p) as view:
                    if (
                        view.size != (360, 480)
                        or not view.convert("RGBA").getchannel("A").getbbox()
                    ):
                        raise ValueError(p)
                files[f"views/{label}/{k}/{side}.png"] = p.read_bytes()
                views.append(encoded(p.read_bytes()))
            if stage != "fourth":
                item["a" if stage == "prev" else "b"] = dict(
                    png=encoded(data), views=views, score=scores[k][stage]
                )
        files["recommended/" + filename] = raw[1] if choice == "b" else raw[0]
        files["reference/" + filename] = art.read_bytes()
        files[f"design/{k}.json"] = json.dumps(design, indent=2).encode()
        files[f"analysis/{k}.json"] = (folder / "auto" / k / "analysis.json").read_bytes()
        files[f"local7b/{k}.json"] = (folder / "blind5" / (k + ".json")).read_bytes()
        files[f"models/{k}.glb"] = (folder / "fine2" / "models" / (k + ".glb")).read_bytes()
        report[k] = dict(
            choice="4.1" if choice == "b" else "baseline",
            **note,
            votes=votes,
            first=preliminary[k],
            detail=final.get(k, []),
            detail_vs_draft=compare(final[k], "4.1", "draft") if k in changed else None,
            sha256_rgba=hashes,
            inspection=stats,
            clip={v: scores[k][g] for g, v in RENDERERS.items()},
        )
        items.append(item)
    for group in ("jury_fourth", "jury_detail"):
        for name in ("key.json", "votes.json"):
            files[f"blind/{group}/{name}"] = (folder / group / name).read_bytes()
    files["prompts.json"] = (folder / "prompts.json").read_bytes()
    files["review.json"] = json.dumps(report, ensure_ascii=False, indent=2).encode()
    files["README_KO.txt"] = """Skin Lab 4.1 · Java Classic · 64 × 64
recommended에 있는 PNG를 게임에 등록하세요. Classic 팔과 겉층을 켜면 검토 화면처럼 보입니다.
baseline은 3.8 자동 보완본, draft는 첫 독립 심사를 통과한 4.1, 4.1은 부위별 최종본입니다.
reference는 내장 ImageGen으로 만든 창작 원화입니다. 뒷면과 옆면은 추정했습니다.
design에는 웹 UI에 붙여 넣을 설계, views에는 Blender 렌더, models에는 최종 GLB가 있습니다.
review.json의 first와 detail은 재현도와 완성도 순위입니다. 첫 항목이 1순위입니다.
blind 안의 prev는 baseline, fourth는 draft, fine2는 4.1을 뜻합니다. local7b는 별도 진단입니다.
사람이 투표한 결과가 아닙니다. 모델 가중치와 프로그램은 별도입니다.
""".encode("utf-8-sig")
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "SkinLab_4_1_Skins.zip"
    with ZipFile(dest, "x", ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    with ZipFile(dest) as z:
        if z.testzip() or any(z.read(n) != d for n, d in files.items()):
            raise IOError("Invalid archive")
    (out / "SkinLab_4_1.html").write_text(page(items), "utf8")
    (out / "review.json").write_bytes(files["review.json"])
    print(len(items), "cases,", len(files), "ZIP entries")
    print({k: r["votes"] for k, r in report.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    package(args.folder, args.out)
