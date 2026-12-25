"""Rank whole skins and try one isolated edit per visible body region."""

import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import ImageColor

from src.data.skin_arms import convert_arms
from src.data.skin_glb import export_glb
from src.data.skin_render import render_view
from src.inference.finish import filter_shells, finish_skin
from src.inference.front_detail import METHODS, available, refine
from src.inference.reference import caption, layout, palette
from src.inference.reference_report import render_report
from src.inference.reference_style import tailored
from src.inference.retouch import combine, inpaint
from src.inference.review import square
from src.inference.studio import blender_job, review_batch


def front_boxes(arm):
    offset = {"classic": 4, "slim": 3}[arm]
    return {
        "head": (offset, 0, offset + 8, 8),
        "coat": (0, 8, 2 * offset + 8, 20),
        "legs": (offset, 20, offset + 8, 32),
    }


SWATCHES = {"head": "hair", "coat": "top", "legs": "bottom"}


def color_fit(crop, hex_color):
    """Measure closeness of the best matching sixth of a visible surface."""
    pixels = np.asarray(crop.convert("RGB"), dtype=float).reshape(-1, 3)
    distances = np.linalg.norm(pixels - ImageColor.getrgb(hex_color), axis=1)
    return 1.0 - min(1.0, float(np.sort(distances)[: max(1, len(pixels) // 6)].mean()) / 160.0)


def choose(rows, region):
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["fit"])
    if region is None:
        return order
    base = rows[0]
    area = "face" if region == "head" else region
    for index in order:
        row = rows[index]
        if (
            row["changed"]
            and row["fit"] > base["fit"] + 0.001
            and row["local"][region] >= base["local"][region]
            and row["edges"][area] >= min(0.04, base["edges"][area])
        ):
            break
    else:
        index = 0
    return [index] + [i for i in order if i != index]


def evaluate(
    reviewer, folder, skins, labels, prompt, image, parts, colors, region=None, arm="classic"
):
    boxes = front_boxes(arm)
    report, pairs = review_batch(reviewer, folder, skins, arm, prompt, image, region)
    crops = [
        {name: render.crop(boxes[name]) for name in parts}
        for render in (render_view(s, model=arm, scale=1) for s in skins)
    ]
    pictures = list(parts.values())
    for group in crops:
        for crop in group.values():
            factor = 320 // max(crop.size)
            pictures.append(crop.resize((crop.width * factor, crop.height * factor), resample=0))
    embeddings, _ = reviewer.encode(pictures, [prompt])
    vectors = embeddings.reshape(len(skins) + 1, len(parts), -1)
    matches = (vectors[1:] * vectors[0]).sum(axis=2)
    rows = report["rows"]
    for row, label, group, sims in zip(rows, labels, crops, matches, strict=True):
        local = {}
        for name, sim in zip(parts, sims, strict=True):
            match = color_fit(
                group[name], colors["hat" if name == "head" and "hat" in colors else SWATCHES[name]]
            )
            local[name] = 0.75 * float(sim) + 0.25 * match
        fit = 0.35 * row["reference"] + 0.15 * row["text"] + 0.50 * sum(local.values()) / len(local)
        row.update(method=label, local=local, fit=fit)
    order = choose(rows, region)
    return dict(stage=folder.name, region=region, order=order, rows=rows), pairs


def make_finishes(skin, arm, folder, seed):
    """Always keep the selected skin. Compare both refinements of that same atlas."""
    meshes = folder / "models"
    meshes.mkdir(parents=True, exist_ok=False)
    for method in METHODS:
        edited = refine(skin, arm, method=method, seed=seed)
        edited.save(folder / f"{method}.png")
        (meshes / f"{method}.glb").write_bytes(export_glb(edited, arm))
    blender_job(meshes, folder / "renders", batch=True, blend=True)
    return list(METHODS)


def package(folder, history):
    (folder / "index.html").write_text(render_report(history), encoding="utf-8")
    (folder / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    files = [
        "index.html",
        "skin.png",
        "skin.glb",
        "history.json",
        "project/skin.blend",
        "project/front.png",
        "project/back.png",
    ]
    for method in history.get("finishes", []):
        files.extend([f"finishes/{method}.png", f"finishes/models/{method}.glb"])
        files.extend(
            f"finishes/renders/{method}/{name}" for name in ("front.png", "back.png", "skin.blend")
        )
    for step in history["steps"]:
        for row in step["rows"]:
            i = row["index"]
            name = step["stage"]
            files.extend(
                [f"{name}/{i}.png", f"{name}/renders/{i}/front.png", f"{name}/renders/{i}/back.png"]
            )
    with ZipFile(folder / "result.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(folder / path, path)


def add_detail_candidates(skins, labels, detail, seed):
    """Keep every existing candidate. Add up to two variants per source."""
    if detail == "off":
        return
    methods = METHODS if detail == "both" else (detail,)
    if not set(methods).issubset(available()):
        raise ValueError("선택한 정면 보정 모델이 없습니다. 가중치를 확인하세요.")
    sources = [0]
    if labels[-1].startswith("preset-"):
        sources.append(len(skins) - 1)
    seen = {s.tobytes() for s in skins}
    for i in sources:
        for method in methods:
            edited = refine(skins[i], method=method, seed=seed)
            key = edited.tobytes()
            if key not in seen:
                seen.add(key)
                skins.append(edited)
                labels.append(f"{method}-{labels[i]}")


def generate_all(
    pipe,
    reviewer,
    image,
    info,
    folder,
    *,
    variant,
    arm="classic",
    seed=42,
    count=3,
    rounds=2,
    scale=0.4,
    use_style=True,
    extra="",
    detail="off",
    progress=lambda *args: None,
):
    from src.inference.generate_sdxl import generate_skin_sdxl

    if (
        not 1 <= count <= 4
        or not 0 <= rounds <= 3
        or not 0 <= scale <= 1
        or not 0 <= seed <= 2**31 - 1
    ):
        raise ValueError("생성 설정 범위를 확인해 주세요.")
    if arm not in ("classic", "slim"):
        raise ValueError("Unknown arm type")
    if detail not in ("off", "final", "both", *METHODS):
        raise ValueError("알 수 없는 정면 보정 방식입니다.")
    if detail in ("final", "both") and set(available()) != set(METHODS):
        raise ValueError("두 보정 모델을 모두 설치해 주세요.")
    parts, ratios = layout(image, info["framing"])
    colors = palette(parts, info)
    prompt = caption(info, extra)
    ref = square(image)
    skins = []
    labels = []
    for i in range(count):
        progress(0.25 + 0.32 * i / count, f"SDXL  {i + 1} / {count}")
        pipe.set_ip_adapter_scale(scale)
        raw = generate_skin_sdxl(pipe, prompt, seed=seed + i, reference_image=ref)
        skins.append(finish_skin(filter_shells(raw, policy="auto"), colors=32, symmetry=0.6))
        labels.append(f"sdxl-{seed + i}")
    if use_style:
        styled, applied = tailored(skins[0], info, colors, parts)
        if applied:
            skins.append(styled)
            labels.append("preset-" + "-".join(applied))
    if detail != "final":
        add_detail_candidates(skins, labels, detail, seed)
    skins = [convert_arms(s, "classic", arm) for s in skins]
    progress(0.57, "Blender 렌더 및 부위별 비교")
    first, pairs = evaluate(
        reviewer, folder / "initial", skins, labels, prompt, image, parts, colors, arm=arm
    )
    steps = [first]
    current = skins[first["order"][0]]
    history = dict(
        version="2.7",
        detail=detail,
        detail_settings=dict(strength=0.6, protect_eyes=True) if detail != "off" else None,
        arm=arm,
        segmentation=image.info.get("segmentation", "unknown"),
        variant=variant,
        seed=seed,
        count=count,
        rounds=rounds,
        scale=scale,
        use_style=use_style,
        prompt=prompt,
        description=info,
        colors=colors,
        boundaries=ratios,
        steps=steps,
    )
    remaining = list(parts)
    for i in range(min(rounds, len(parts))):
        last = steps[-1]
        local = last["rows"][last["order"][0]]["local"]
        region = min(remaining, key=local.get)
        remaining.remove(region)
        progress(0.63 + 0.3 * i / min(rounds, len(parts)), f"{region} · 부분 재생성 및 비교")
        edit_seed = seed + 100 + i
        edited = inpaint(
            pipe,
            current,
            prompt,
            region,
            edit_seed,
            strength=0.9,
            reference=square(parts[region]),
            ref_scale=scale,
            arm=arm,
        )
        proposals = [current, edited]
        methods = ["keep", f"inpaint-{edit_seed}"]
        donor = max(first["rows"], key=lambda row: row["local"][region])
        merged = combine(current, skins[donor["index"]], region, arm)
        if merged.tobytes() != current.tobytes():
            proposals.append(merged)
            methods.append("from-" + donor["method"])
        step, _ = evaluate(
            reviewer,
            folder / f"edit-{i + 1}",
            proposals,
            methods,
            prompt,
            image,
            parts,
            colors,
            region,
            arm=arm,
        )
        steps.append(step)
        current = proposals[step["order"][0]]
    progress(0.94, "Blender 프로젝트와 결과 ZIP 저장")
    current.save(folder / "skin.png")
    (folder / "skin.glb").write_bytes(export_glb(current, arm))
    blender_job(folder / "skin.glb", folder / "project", blend=True)
    if detail == "final":
        progress(0.97, "최종 스킨에서 정면 복원과 무늬 변형 비교")
        history["finishes"] = make_finishes(current, arm, folder / "finishes", seed)
    package(folder, history)
    return history, pairs
