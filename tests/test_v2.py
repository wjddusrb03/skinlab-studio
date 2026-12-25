import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from scripts.generate_gepo import sample
from src.data.skin_format import UNUSED_REGIONS, get_body_parts, uv_masks
from src.data.skin_glb import export_glb
from src.data.skin_io import detect_model_type
from src.data.skin_render import render_view
from src.inference.gepo import geometry
from src.inference.finish import audit, decode_atlas, finish_skin
from src.inference.region_edit import apply_edits
from src.inference.symmetry import enforce_symmetry
from src.training.preprocess import apply_uv_mask

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/showcase_skins/skins"


class SkinTests(unittest.TestCase):
    def test_uv(self):
        for model, count in (("classic", 3264), ("slim", 3136)):
            valid, base = uv_masks(model)
            self.assertEqual(int(valid.sum()), count)
            self.assertEqual(int(base.sum()), count // 2)
            self.assertTrue(valid[48:52, 4:12].all())
            hit = np.zeros((64, 64), int)
            for uv in get_body_parts(model).values():
                for x, y, u, v in uv.faces().values():
                    hit[y:v, x:u] += 1
            np.testing.assert_array_equal(valid, hit)
            im = apply_uv_mask(Image.new("RGBA", (64, 64), "blue"), model)
            self.assertEqual(detect_model_type(im), model)
            if model == "classic":
                for x, y, u, v in UNUSED_REGIONS:
                    hit[y:v, x:u] += 1
                self.assertTrue((hit == 1).all())

    def test_key_and_median(self):
        image = Image.new("RGB", (768, 768), "#CC33CC")
        image.putpixel((102, 102), (0, 0, 0))
        im = decode_atlas(image, sampling="median")
        self.assertEqual(im.getpixel((8, 8)), (204, 51, 204, 255))
        self.assertEqual(im.getpixel((40, 8))[3], 0)
        self.assertEqual(decode_atlas(Image.new("RGB", (64, 64), "#FF00FF")).getbbox(), None)

    def test_keep_alpha_and_asymmetry(self):
        img = Image.new("RGBA", (64, 64))
        img.putpixel((40, 8), (10, 23, 44, 105))
        img.putpixel((44, 36), (20, 80, 99, 255))
        sym = enforce_symmetry(img, strength=0.6)
        self.assertEqual(sym.tobytes(), img.tobytes())
        img.putpixel((8, 8), (120, 120, 120, 255))
        self.assertEqual(finish_skin(img, colors=2).getpixel((40, 8))[3], 105)

    def test_repair(self):
        im = Image.new("RGBA", (64, 64), "red")
        im.paste((0, 0, 255, 255), (8, 8, 16, 16))
        im.putpixel((8, 8), (0, 0, 0, 0))
        self.assertEqual(finish_skin(im).getpixel((8, 8)), (0, 0, 255, 255))
        with self.assertRaises(ValueError):
            finish_skin(Image.new("RGBA", (64, 64)))
        with self.assertRaises(ValueError):
            finish_skin(Image.new("RGBA", (32, 64)))

    def test_gallery(self):
        paths = list(EXAMPLES.glob("*.png"))
        self.assertGreaterEqual(len(paths), 38)
        for path in paths:
            with self.subTest(path=path), Image.open(path) as im:
                fixed = finish_skin(im, symmetry=0.6)
                result = audit(fixed)
                self.assertLessEqual(result["colors"], 32)
                self.assertEqual(result["base_gaps"] + result["unused"], 0)
                self.assertEqual(finish_skin(fixed).tobytes(), fixed.tobytes())

    def test_edit_boundaries(self):
        with Image.open(next(EXAMPLES.glob("13_*.png"))) as im:
            im = im.convert("RGBA")
        commands = json.loads((ROOT / "examples/jacket.json").read_text())
        allowed = ["jacket", "right_sleeve", "left_sleeve"]
        edited = apply_edits(im, commands, allowed)
        diff = (np.array(edited) != np.array(im)).any(axis=2)
        self.assertTrue(diff.any())
        for part in allowed:
            x, y, u, v = get_body_parts()[part].front
            diff[y:v, x:u] = False
        self.assertFalse(diff.any())
        for invalid in ({"part": "head"}, {"box": [-1, 2, 3, 4]}, {"box": [0, 0, 9, 12]}):
            with self.assertRaises(ValueError):
                apply_edits(im, [commands[0] | invalid], allowed)

    def test_gepo_planes(self):
        for model, width in (("classic", 4), ("slim", 3)):
            valid, base = uv_masks(model)
            maps = geometry(model)
            self.assertEqual(maps.shape, (10, 64, 64))
            np.testing.assert_array_equal(maps[2:8].sum(axis=0), valid)
            np.testing.assert_array_equal(maps[8], base)
            np.testing.assert_array_equal(maps[9], valid & ~base)
            np.testing.assert_allclose(maps[0, 0], np.linspace(-1, 1, 64))
            np.testing.assert_array_equal(maps[1], maps[0].T)
            self.assertEqual(maps[4, 20].sum(), 2 * (width + 4))
            self.assertEqual(maps[2, 8, 40], 1)
            self.assertEqual(maps[5, 52, 36], 1)

    def test_gepo_contract(self):
        pipe = Mock()
        im = Image.new("RGBA", (64, 64), "green")
        pipe.sample.return_value = im, im, {}
        with tempfile.TemporaryDirectory() as tmp:
            path = sample(pipe, "green", "slim", 42, Path(tmp))
            pipe.sample.assert_called_once_with("green", "alex", 42, guidance_scale=5.0)
            with Image.open(path) as result:
                self.assertEqual(audit(result, "slim")["unused"], 0)
                self.assertEqual(render_view(result, "left", "slim", 1).getbbox(), (3, 0, 11, 32))
            with self.assertRaises(FileExistsError):
                sample(pipe, "green", "slim", 42, Path(tmp))

    def test_glb(self):
        with Image.open(next(EXAMPLES.glob("13_*.png"))) as source:
            for model in ("classic", "slim"):
                skin = finish_skin(source, model=model)
                raw = export_glb(skin, model)
                tag, version, total, n, kind = struct.unpack_from("<4sIII4s", raw)
                self.assertEqual((tag, version, total, kind), (b"glTF", 2, len(raw), b"JSON"))
                gltf = json.loads(raw[20 : 20 + n])
                self.assertEqual(len(gltf["nodes"]), 12)
                self.assertEqual({k["name"] for k in gltf["nodes"]}, set(get_body_parts(model)))
                blob = raw[28 + n :]
                for view in gltf["bufferViews"]:
                    self.assertEqual(view["byteOffset"] % 4, 0)
                    self.assertLessEqual(view["byteOffset"] + view["byteLength"], len(blob))
                view = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
                png = Image.open(io.BytesIO(blob[view["byteOffset"] :]))
                self.assertEqual(png.tobytes(), skin.tobytes())
                for mesh in gltf["meshes"]:
                    attrs = mesh["primitives"][0]["attributes"]
                    data = gltf["accessors"][attrs["POSITION"]]
                    offset = gltf["bufferViews"][data["bufferView"]]["byteOffset"]
                    tris = np.frombuffer(blob, "<f4", count=108, offset=offset).reshape(12, 3, 3)
                    a, b, c = tris.transpose(1, 0, 2)
                    self.assertTrue((np.sum(np.cross(b - a, c - a) * a, axis=1) > 0).all())
