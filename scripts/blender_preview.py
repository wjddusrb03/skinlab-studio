"""Render a project GLB with Blender in a separate background process."""

import argparse
import sys
from math import hypot
from pathlib import Path

import bpy
from mathutils import Vector

DEFAULT_VIEWS = (("back", (-4, 9, 3.8)), ("front", (4, -9, 3.8)))
# Character's left is +X. Match the front camera's elevation at either side.
SIDE_DISTANCE = hypot(4, 9)
SIDE_VIEWS = (("left", (SIDE_DISTANCE, 0, 3.8)), ("right", (-SIDE_DISTANCE, 0, 3.8)))


def pixel_material(mat):
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    image = next(n.image for n in nodes if n.type == "TEX_IMAGE")
    if tuple(image.size) != (64, 64):
        raise ValueError("Expected embedded 64x64 texture")
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Closest"
    tex.location = (-680, 320)
    normal = nodes.new("ShaderNodeNewGeometry")
    normal.location = (-900, -80)
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = (-0.16, -0.10, 0.30)
    dot.location = (-640, -80)
    links.new(normal.outputs["Normal"], dot.inputs[0])
    strength = nodes.new("ShaderNodeMath")
    strength.operation = "ADD"
    strength.inputs[1].default_value = 0.84
    strength.location = (-430, -80)
    links.new(dot.outputs["Value"], strength.inputs[0])
    emission = nodes.new("ShaderNodeEmission")
    emission.location = (-200, 100)
    links.new(tex.outputs["Color"], emission.inputs["Color"])
    links.new(strength.outputs[0], emission.inputs["Strength"])
    mix = nodes.new("ShaderNodeMixShader")
    mix.location = (50, 300)
    clear = nodes.new("ShaderNodeBsdfTransparent")
    clear.location = (-200, 340)
    links.new(tex.outputs["Alpha"], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(emission.outputs[0], mix.inputs[2])
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, 300)
    links.new(mix.outputs[0], output.inputs["Surface"])


def render(path, out, save, views=DEFAULT_VIEWS):
    if not bpy.app.background:
        raise RuntimeError("Use a separate Blender process with --background")
    if not path.is_file() or path.suffix.lower() != ".glb":
        raise ValueError(path)
    out.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    scene = bpy.context.scene
    parts = [obj for obj in scene.objects if obj.type == "MESH"]
    if len(parts) != 12 or not all(obj.data.uv_layers for obj in parts):
        raise ValueError("Expected a 12-part skin with UVs")
    for mat in {obj.active_material for obj in parts}:
        pixel_material(mat)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6
    scene.cycles.use_denoising = False
    scene.cycles.transparent_max_bounces = 16
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = 360
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.43
    for name, pos in views:
        cam.location = pos
        cam.rotation_euler = (Vector((0, 0, 1)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.ops.render.render()
        bpy.data.images["Render Result"].save_render(str(out / (name + ".png")), scene=scene)
    if save:
        bpy.ops.file.pack_all()
        scene.render.filepath = "//render.png"
        # Keep the scene and its dependencies without local file browser history.
        bpy.data.libraries.write(str(out / "skin.blend"), {scene})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("glb", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--blend", action="store_true")
    ap.add_argument("--batch", action="store_true", help="Input directory of project GLBs")
    ap.add_argument(
        "--four-views", action="store_true", help="Also render character left and right"
    )
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    # Render front last so saved scenes still open with the front camera.
    views = SIDE_VIEWS + DEFAULT_VIEWS if args.four_views else DEFAULT_VIEWS
    if args.batch:
        paths = sorted(args.glb.resolve().glob("*.glb"))
        if not paths:
            ap.error("No GLB in input folder")
        required = [f"{name}.png" for name, _ in views]
        if args.blend:
            required.append("skin.blend")
        for path in paths:
            dest = args.out.resolve() / path.stem
            if not dest.exists():
                render(path, dest, args.blend, views)
            elif not all((dest / name).is_file() for name in required):
                raise ValueError(f"Incomplete render at {dest}. Choose a fresh output.")
    else:
        render(args.glb.resolve(), args.out.resolve(), args.blend, views)
