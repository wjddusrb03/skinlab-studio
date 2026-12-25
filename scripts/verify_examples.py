"""Check the published examples, metrics and links without model weights or a GPU."""

import io
import json
import re
import struct
from collections import Counter
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from PIL import Image

from src.inference.finish import audit

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
IDS = [f"{group}{i:02d}" for group, n in zip("EGHI", (12, 4, 4, 4), strict=True) for i in range(1, n + 1)]


def check(condition, context):
    if not condition:
        raise ValueError(context)


def json_file(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_glb(folder, pixels):
    raw = (folder / "skin.glb").read_bytes()
    tag, version, total, size, kind = struct.unpack_from("<4sIII4s", raw)
    check((tag, version, total, kind) == (b"glTF", 2, len(raw), b"JSON"), folder)
    scene = json.loads(raw[20 : 20 + size])
    check(len(scene["nodes"]) == 12, folder)
    view = scene["bufferViews"][scene["images"][0]["bufferView"]]
    offset = 28 + size + view["byteOffset"]
    with Image.open(io.BytesIO(raw[offset : offset + view["byteLength"]])) as texture:
        check(texture.size == (64, 64) and texture.convert("RGBA").tobytes() == pixels, folder)


def check_example(folder, bundle):
    label = folder.name
    info = json_file(folder / "details.json")
    with Image.open(folder / "input.png") as source, Image.open(folder / "cutout.png") as cut:
        check(source.size == cut.size and cut.mode == "RGBA", label)
        check(source.convert("RGB").tobytes() == cut.convert("RGB").tobytes(), label)
        check(cut.getchannel("A").getbbox(), label)
    with Image.open(folder / "skin.png") as skin:
        check(skin.mode == "RGBA" and skin.size == (64, 64), label)
        uv = audit(skin)
        check(uv == info["uv"] and all(uv[k] == 0 for k in ("base_gaps", "partial_outer", "unused")), label)
        check_glb(folder, skin.tobytes())
    check(bundle.read(label + ".png") == (folder / "skin.png").read_bytes(), label)
    for face in ("front", "left", "back", "right"):
        with Image.open(folder / (face + ".png")) as render:
            box = render.getchannel("A").getbbox()
            check(render.size == (360, 480) and box and box[3] - box[1] >= 300, (label, face))


def check_reports():
    reports = ROOT / "docs/metrics"
    votes = json_file(reports / "results.json")
    totals = json_file(reports / "totals.json")
    for category in ("clothing", "overall"):
        values = votes[category].values()
        check(len(values) == 12, category)
        for row in values:
            top, count = Counter(row["votes"]).most_common(1)[0]
            check(row["result"] == (top if count >= 2 else "tie"), category)
        check(Counter(row["result"] for row in values) == totals[category], category)
    for version in ("clean", "detail"):
        passed = sum(r["result"] == "Y" for k, r in votes["mask"].items() if k.endswith("_" + version))
        check(passed == totals["mask"][version], version)
    rows = json_file(reports / "metrics.json")
    for height, record in json_file(reports / "summary.json").items():
        for version, summary in record.items():
            scores = [r[version]["iou"] for r in rows if r["height"] == int(height)]
            check(len(scores) == 5 and median(scores) == summary["iou"], height)
            check(sum(x >= 0.8 for x in scores) == summary["passed"], height)
    digits = json_file(reports / "digits.json")
    for label, expected in digits["actual"].items():
        info = json_file(EXAMPLES / label / "details.json")
        number = info["detail66"].get("print", {}).get("number")
        check(number == digits["outputs"][label]["full"] == expected, label)


def check_docs():
    gallery = (EXAMPLES / "index.html").read_text(encoding="utf8")
    check(" ".join(IDS) in gallery, "Gallery IDs")
    for md in [*ROOT.glob("*.md"), *EXAMPLES.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
        for relative in re.findall(r'(?:\]\(|(?:src|href)=")([^"\s)]+)', md.read_text(encoding="utf8")):
            if relative.startswith(("https://", "http://", "#")):
                continue
            target = (md.parent / relative.split("#")[0]).resolve()
            check(target.is_relative_to(ROOT) and target.exists(), f"{md.name} → {relative}")


def main():
    with ZipFile(EXAMPLES / "Skins24.zip") as bundle:
        check(sorted(bundle.namelist()) == [k + ".png" for k in IDS], "Skins24.zip")
        for label in IDS:
            check_example(EXAMPLES / label, bundle)
    check_reports()
    check_docs()
    print("OK | 24 inputs, cutouts, Classic skins and GLBs | 96 views | ZIP, reports and links")


if __name__ == "__main__":
    main()
