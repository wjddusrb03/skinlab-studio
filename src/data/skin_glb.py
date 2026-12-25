"""Portable glTF 2.0 preview for Blender. Y up, front +Z, image origin top left."""

import io
import json
import struct

import numpy as np
from PIL import Image

from src.data.skin_format import BASE_PARTS, ModelType, get_body_parts, uv_masks


def _faces(x, y, z):
    # Each face lists its top-left, bottom-left, bottom-right and top-right.
    return {
        "front": [(-x, y, z), (-x, -y, z), (x, -y, z), (x, y, z)],
        "back": [(x, y, -z), (x, -y, -z), (-x, -y, -z), (-x, y, -z)],
        "left": [(x, y, z), (x, -y, z), (x, -y, -z), (x, y, -z)],
        "right": [(-x, y, -z), (-x, -y, -z), (-x, -y, z), (-x, y, z)],
        "top": [(-x, y, -z), (-x, y, z), (x, y, z), (x, y, -z)],
        "bottom": [(-x, -y, z), (-x, -y, -z), (x, -y, -z), (x, -y, z)],
    }


def export_glb(image: Image.Image, model: ModelType = "classic") -> bytes:
    """Embed the unmodified RGBA atlas and twelve independently named cuboids."""
    uv_masks(model)
    if image.size != (64, 64):
        raise ValueError("Expected a 64x64 skin")
    width = 4 if model == "classic" else 3
    body = {
        "head": (0, 28, 8, 8, 8, "hat"),
        "body": (0, 18, 8, 12, 4, "jacket"),
        "left_leg": (2, 6, 4, 12, 4, "left_pants"),
        "right_leg": (-2, 6, 4, 12, 4, "right_pants"),
        "left_arm": (4 + width / 2, 18, width, 12, 4, "left_sleeve"),
        "right_arm": (-4 - width / 2, 18, width, 12, 4, "right_sleeve"),
    }
    blob = bytearray()
    views, accessors, nodes, meshes = [], [], [], []

    def view(data):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        return len(views) - 1

    def attribute(values, kind):
        arr = np.asarray(values, dtype="<f4")
        item = {
            "bufferView": view(arr.tobytes()),
            "componentType": 5126,
            "count": len(arr),
            "type": kind,
        }
        if kind == "VEC3":
            item.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        accessors.append(item)
        return len(accessors) - 1

    atlas = get_body_parts(model)
    for part, (cx, cy, w, h, d, outer) in body.items():
        for name in (part, outer):
            shell = name not in BASE_PARTS
            pad = (0.5 if name == "hat" else 0.25) if shell else 0
            # Avoid co-planar overlap along cuffs and waistlines in Blender.
            # Sub-pixel separation changes only mesh depth, never the atlas.
            depth = d / 2 + pad
            if shell and name != "hat":
                depth += {
                    "jacket": 0.015,
                    "left_sleeve": 0.01,
                    "right_sleeve": 0.01,
                    "left_pants": 0.005,
                }.get(name, 0)
            positions, coords = [], []
            for face, corners in _faces(w / 2 + pad, h / 2 + pad, depth).items():
                x, y, u, v = atlas[name].faces()[face]
                tex = [(x, y), (x, v), (u, v), (u, y)]
                for i in (0, 1, 2, 0, 2, 3):
                    positions.append([a / 16 for a in corners[i]])
                    coords.append([a / 64 for a in tex[i]])
            attrs = {
                "POSITION": attribute(positions, "VEC3"),
                "TEXCOORD_0": attribute(coords, "VEC2"),
            }
            nodes.append({"name": name, "mesh": len(meshes), "translation": [cx / 16, cy / 16, 0]})
            meshes.append(
                {"name": name, "primitives": [{"attributes": attrs, "material": int(shell)}]}
            )

    buf = io.BytesIO()
    image.convert("RGBA").save(buf, format="PNG")
    image_view = view(buf.getvalue())
    pbr = {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1}
    doc = {
        "asset": {"version": "2.0", "generator": "mc-skin-gen"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
        "images": [{"bufferView": image_view, "mimeType": "image/png"}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
        "textures": [{"source": 0, "sampler": 0}],
        "materials": [
            {"name": "Base", "pbrMetallicRoughness": pbr},
            {"name": "Overlay", "alphaMode": "BLEND", "pbrMetallicRoughness": pbr},
        ],
    }
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )
