"""Render only our own GLBs and keep a reproducible review folder."""

import json
import os
from pathlib import Path
import subprocess

from PIL import Image

from src.data.skin_glb import export_glb
from src.inference.retouch import changes, validate_skin
from src.inference.review import decision, inspect_pixels, face_imbalance

BLENDER = Path(
    os.getenv("SKIN_BLENDER", "checkpoints/tools/blender-4.5.13-windows-x64/blender.exe")
)


def blender_job(source, out, *, batch=False, blend=False, four_views=False):
    if not BLENDER.is_file():
        raise FileNotFoundError("SKIN_BLENDER 경로를 확인해 주세요.")
    script = Path(__file__).resolve().parents[2] / "scripts/blender_preview.py"
    folder = out.resolve().parent
    command = [
        str(BLENDER.resolve()),
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "-t",
        "6",
        "--python-exit-code",
        "1",
        "-P",
        str(script),
        "--",
        str(source.resolve()),
        str(out.resolve()),
    ]
    if batch:
        command.append("--batch")
    if blend:
        command.append("--blend")
    if four_views:
        command.append("--four-views")
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(folder / "blender_user"))
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    try:
        with (folder / "blender.log").open("wb") as log:
            subprocess.run(
                command,
                timeout=180,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(f"Blender 실행 실패 · {folder}/blender.log 확인") from exc


def read_pair(folder):
    pair = []
    for view in ("front", "back"):
        with Image.open(folder / (view + ".png")) as image:
            pair.append(image.convert("RGBA"))
    return pair


def preview(pair):
    w, h = pair[0].size
    im = Image.new("RGB", (2 * w, h), "#e4e9ea")
    for i, view in enumerate(pair):
        im.paste(view, (i * w, 0), view)
    return im


def review_batch(
    reviewer,
    folder,
    skins,
    arm,
    prompt,
    reference=None,
    region=None,
    protect_simple=True,
    prefer_balance=True,
    metadata=None,
):
    if not prompt.strip() or not 1 <= len(skins) <= 9:
        raise ValueError("영어 설명과 1~9개 후보가 필요합니다.")
    meshes = folder / "models"
    meshes.mkdir(exist_ok=False, parents=True)
    rows = []
    for i, skin in enumerate(skins):
        validate_skin(skin, arm)
        delta = changes(skins[0], skin, region, arm) if region else None
        rows.append(
            dict(
                index=i,
                changed=delta,
                imbalance=face_imbalance(skin, arm),
                edges=inspect_pixels(skin, arm),
            )
        )
        (meshes / f"{i}.glb").write_bytes(export_glb(skin, arm))
        skin.save(folder / f"{i}.png")
    blender_job(meshes, folder / "renders", batch=True)
    pairs = [read_pair(folder / "renders" / str(i)) for i in range(len(rows))]
    scores = reviewer.score(pairs, prompt, reference)
    for row, score in zip(rows, scores, strict=True):
        row.update(score)
    order = decision(rows, region, protect_simple, prefer_balance)
    report = dict(
        prompt=prompt,
        arm=arm,
        region=region,
        reference=reference is not None,
        protect_simple=protect_simple,
        prefer_balance=prefer_balance,
        order=order,
        rows=rows,
        settings=metadata or {},
    )
    (folder / "review.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report, pairs
