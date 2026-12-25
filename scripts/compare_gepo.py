"""Export GLBs or build a portable, offline comparison from matched captures."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from statistics import median

from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.finish import audit

SETS = {"pa": "comparison/nearest", "low": "gepo2", "high": "gepo5"}


def png(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def preview(path):
    data = BytesIO()
    with Image.open(path) as image:
        image.save(data, format="WEBP", lossless=True, method=2)
    return "data:image/webp;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def build(root, export):
    rows = []
    times = {key: [] for key in SETS}
    peaks = {key: [] for key in SETS}
    for capture in sorted((root / "capture").glob("*.json")):
        name = capture.stem
        meta = json.loads(capture.read_text(encoding="utf-8"))
        prompt = meta["prompt"].removeprefix("mcskin_v1, ")
        row = dict(id=name, prompt=prompt, seed=meta["seed"])
        for key, folder in SETS.items():
            path = root / folder / (name + ".png")
            with Image.open(path) as skin:
                metrics = audit(skin)
                if metrics["unused"] or metrics["base_gaps"]:
                    raise ValueError(f"Invalid atlas at {path}")
                if export:
                    glb = root / "models" / f"{key}_{name}.glb"
                    glb.parent.mkdir(parents=True, exist_ok=True)
                    data = export_glb(skin)
                    if glb.exists() and glb.read_bytes() != data:
                        raise ValueError(f"Stale comparison folder: {glb.parent}")
                    glb.write_bytes(data)
                    continue
            record = meta
            if key != "pa":
                record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                if (
                    record["seed"] != meta["seed"]
                    or record["prompt"] != prompt
                    or record["model_type"] != "steve"
                    or record["steps"] != 40
                    or record["guidance_scale"] != {"low": 2, "high": 5}[key]
                ):
                    raise ValueError(f"Unmatched capture: {name}")
            times[key].append(record["seconds"])
            peaks[key].append(record["peak_mib"])
            view = root / "renders" / f"{key}_{name}"
            row[key] = dict(
                png=png(path),
                front=preview(view / "front.png"),
                back=preview(view / "back.png"),
                colors=metrics["colors"],
            )
        rows.append(row)
    if not rows:
        raise ValueError("Missing capture data")
    if export:
        return
    stats = {key: [round(median(times[key]), 2), round(max(peaks[key]))] for key in SETS}
    print(len(rows), stats)
    payload = json.dumps(dict(stats=stats, rows=rows)).replace("<", r"\u003c")
    return (
        Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace("__DATA__", payload)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("eval"))
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("eval/Gepo_vs_pa_v2.html"))
    args = parser.parse_args()
    page = build(args.root, args.export)
    if page:
        args.out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
