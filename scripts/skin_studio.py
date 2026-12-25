"""Self-contained browser editor sharing UV masks and vertices with the GLB exporter."""

import base64
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from src.data.skin_glb import export_glb
from src.data.skin_format import BASE_PARTS, get_body_parts
from src.inference.atelier import regions
from src.inference.retouch import validate_skin

PRESETS = {
    "coat": [0, 1, 0, 0],
    "head": [1, 1, 0, 0],
    "legs": [0, 1, 1, 1],
    "full": [1, 1, 1, 1],
    "tie": None,
}


def decode_votes(data, keys, identity=None):
    if data.get("version") != "2.9" or (identity is not None and data.get("dataset") != identity):
        raise ValueError("Wrong 2.9 dataset")
    groups = data.get("groups", [])
    if [g.get("label") for g in groups] != ["완성도", "원화 재현도"]:
        raise ValueError("Expected the two 2.9 questions")
    result = []
    for g in groups:
        row = {}
        for answer in g["answers"]:
            i, k = answer["index"], answer["pick"]
            if (
                type(i) is not int
                or i in row
                or not 0 <= i < len(keys)
                or (k != "tie" and k not in keys[i])
                or k not in PRESETS
            ):
                raise ValueError("Invalid vote")
            row[i] = k
        if len(row) != len(keys):
            raise ValueError("Missing answers")
        result.append([row[i] for i in range(len(keys))])
    return list(zip(*result, strict=True))


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def geometry(arm):
    """Obtain quads directly from the triangles of the local GLB exporter."""
    model = export_glb(Image.new("RGBA", (64, 64)), arm)
    length = struct.unpack_from("<I", model, 12)[0]
    doc = json.loads(model[20 : 20 + length])
    parts = get_body_parts(arm)
    faces = []
    for node in doc["nodes"]:
        name = node["name"]
        item = doc["meshes"][node["mesh"]]["primitives"][0]
        view = doc["accessors"][item["attributes"]["POSITION"]]["bufferView"]
        offset = 28 + length + doc["bufferViews"][view]["byteOffset"]
        vertices = np.frombuffer(model, dtype="<f4", count=108, offset=offset).reshape(6, 6, 3)
        vertices = (vertices + node["translation"]) * 16 - [0, 16, 0]
        for v, face in zip(
            vertices, ("front", "back", "left", "right", "top", "bottom"), strict=True
        ):
            corners = v[[0, 5, 1]].round(4).tolist()
            faces.append([int(name not in BASE_PARTS), parts[name].faces()[face], *corners])
    masks = regions(arm)
    index = np.zeros((64, 64), dtype="uint8")
    for number, mask in enumerate(masks.values()):
        index[mask] = number
    return dict(faces=sorted(faces, key=lambda face: face[0]), index=encode(index.tobytes()))


def entry(reference, images, arm, votes=None, *, confirmed=None, usual=None, suggestion=None):
    for image in images:
        validate_skin(image, arm)
    if len(images) not in (3, 4):
        raise ValueError("Expected input, matched and detail layers")
    for choice in [confirmed, usual, suggestion]:
        if choice is not None and (
            len(choice) != 4
            or not all(
                type(k) is int and (0 <= k < 3 or (k == 3 and len(images) == 4 and j in (1, 2)))
                for j, k in enumerate(choice)
            )
        ):
            raise ValueError("Invalid source layers")
    import io

    stream = io.BytesIO()
    reference.convert("RGBA").save(stream, "PNG")
    return dict(
        arm=arm,
        confirmed=confirmed,
        usual=usual,
        suggestion=suggestion,
        ref="data:image/png;base64," + encode(stream.getvalue()),
        layers=[encode(im.convert("RGBA").tobytes()) for im in images],
        votes=[PRESETS[v] for v in votes] if votes is not None else None,
    )


def studio(cases):
    if not cases:
        raise ValueError("Empty gallery")
    models = {arm: geometry(arm) for arm in sorted({c["arm"] for c in cases})}
    content = json.dumps(dict(models=models, cases=cases), separators=(",", ":"), allow_nan=False)
    key = hashlib.sha256(content.encode()).hexdigest()[:16]
    template = Path(__file__).with_name("skin_studio.html").read_text(encoding="utf-8")
    return template.replace("/*STUDIO*/null", content.replace("<", r"\u003c")).replace(
        "__SESSION__", key
    )


def export_advice(
    folder, reference, prepared, info, images, arm, counts, reviewer, html_name="studio.html"
):
    from src.inference.adviser import choose_layers
    from src.inference.atelier import assemble
    from src.inference.portrait32 import portrait_options
    from src.inference.face33 import face_options, head_crop
    from src.inference.garment34 import garment_options
    from src.inference.reference35 import reference_style
    from src.inference.wardrobe import extract, to_hex

    layers, report = choose_layers(reviewer, images, arm, prepared, info, counts)
    case = entry(reference, layers, arm, usual=report["usual"], suggestion=report["choice"])
    colors = {k: to_hex(v) for k, v in extract(prepared, info).items()}
    signature, report["style35"] = reference_style(images[0], arm, prepared, info)
    report["style36"] = report["style35"]
    case["signature"] = encode(signature.convert("RGBA").tobytes())
    start = assemble(images, report["usual"], arm)
    outfits, report["garment"], crop = garment_options(start, arm, info, colors, prepared)
    case["outfits"] = [encode(im.tobytes()) for im in outfits]
    report["outfits"] = ["tailored", "torso", "sleeves"] if outfits else []
    if outfits:
        import io

        stream = io.BytesIO()
        crop.save(stream, "PNG")
        case["garment_crop"] = "data:image/png;base64," + encode(stream.getvalue())
    portraits = portrait_options(start, arm, info, colors)
    faces, report["face_generation"] = face_options(start, arm, info, colors, prepared, reviewer)
    case["faces"] = [encode(im.tobytes()) for im in faces]
    if faces:
        import io

        buffer = io.BytesIO()
        head_crop(prepared, info["framing"]).save(buffer, "PNG")
        case["crop"] = "data:image/png;base64," + encode(buffer.getvalue())
    report["faces"] = ["face_a", "face_b"] if faces else []
    case["portraits"] = [encode(im.tobytes()) for im in portraits]
    report["portraits"] = ["portrait", "face", "hidden"] if portraits else []
    html = studio([case])
    (folder / html_name).write_text(html, encoding="utf-8")
    (folder / "advice.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    signature.save(folder / "signature.png")
    files = [html_name, "advice.json", "signature.png"]
    for key, im in zip(
        report["portraits"] + report["faces"] + report["outfits"],
        portraits + faces + outfits,
        strict=True,
    ):
        im.save(folder / (key + ".png"))
        files.append(key + ".png")
    for key, name in (("usual", "preferred.png"), ("choice", "regional.png")):
        if report[key] is not None:
            assemble(images, report[key], arm).save(folder / name)
            files.append(name)
    if report["tone"]:
        layers[3].save(folder / "tone.png")
        files.append("tone.png")
    return files
