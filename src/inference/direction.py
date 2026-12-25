"""Replay data-only art direction on an exact skin revision.

Each stroke addresses one UV face in local coordinates. "." preserves the
source and "-" clears an overlay. All other characters refer to a swatch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.atelier import regions
from src.inference.details import block, rgb
from src.inference.feature_plan import digest, package
from src.inference.retouch import validate_skin

OVERLAYS = {"hat", "jacket", "left_sleeve", "right_sleeve", "left_pants", "right_pants"}


def direct(skin, plan):
    if not isinstance(plan, dict) or plan.get("schema") != "skinlab.uv/1":
        raise ValueError("Unsupported direction plan")
    arm = plan.get("arm")
    if arm not in ("classic", "slim"):
        raise ValueError("Expected classic or slim")
    validate_skin(skin, arm)
    src = np.array(skin.convert("RGBA"))
    if digest(src) != plan.get("source_sha256"):
        raise ValueError("Plan is for a different source texture")
    dst = src.copy()
    masks = regions(arm)
    areas = plan.get("areas")
    if (
        not isinstance(areas, list)
        or not areas
        or any(not isinstance(a, str) or a not in masks for a in areas)
    ):
        raise ValueError("Specify the editable areas")
    allowed = np.logical_or.reduce([masks[a] for a in areas])
    palette = plan.get("palette")
    if not isinstance(palette, dict) or any(
        not isinstance(c, str) or len(c) != 1 or c in ".-" for c in palette
    ):
        raise ValueError("Invalid palette")
    colors = {c: (*rgb(color), 255) for c, color in palette.items()}
    strokes = plan.get("strokes")
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= 256:
        raise ValueError("Expected 1 to 256 strokes")
    parts = get_body_parts(arm)
    for stroke in strokes:
        if not isinstance(stroke, dict):
            raise ValueError("Invalid stroke")
        part, face = stroke.get("part"), stroke.get("face")
        if (
            not isinstance(part, str)
            or not isinstance(face, str)
            or part not in parts
            or face not in parts[part].faces()
        ):
            raise ValueError("Invalid part or face")
        tile = block(dst, parts, part, face)
        editable = block(allowed, parts, part, face)
        x, y, rows = stroke.get("x", 0), stroke.get("y", 0), stroke.get("rows")
        if type(x) is not int or type(y) is not int or min(x, y) < 0:
            raise ValueError("Invalid offset")
        if not isinstance(rows, list) or not rows or y + len(rows) > len(tile):
            raise ValueError("Invalid stroke height")
        for j, row in enumerate(rows, y):
            if not isinstance(row, str) or not row or x + len(row) > tile.shape[1]:
                raise ValueError("Invalid stroke width")
            for i, c in enumerate(row, x):
                if c == ".":
                    continue
                if not editable[j, i]:
                    raise ValueError("Stroke outside declared area")
                if c == "-" and part in OVERLAYS:
                    tile[j, i] = 0
                elif c in colors:
                    tile[j, i] = colors[c]
                else:
                    raise ValueError("Unknown swatch or transparent base pixel")
    changed = np.any(src != dst, axis=2)
    if not changed.any():
        raise ValueError("Plan made no changes")
    out = Image.fromarray(dst)
    validate_skin(out, arm)
    report = dict(
        plan,
        result_sha256=digest(dst),
        changed={a: int(np.count_nonzero(changed & masks[a])) for a in masks},
    )
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    with Image.open(args.source) as skin:
        result, report = direct(skin, plan)
        if "result_sha256" in plan and report["result_sha256"] != plan["result_sha256"]:
            raise ValueError("Result digest mismatch")
        args.output.mkdir(parents=True, exist_ok=False)
        package(args.output, skin, result, report)


if __name__ == "__main__":
    main()
