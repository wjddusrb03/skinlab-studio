"""Slim conversion, reference segmentation and isolated accessory edits."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.data.skin_arms import convert_arms
from src.data.skin_format import get_body_parts, uv_masks
from src.inference.details import block
from src.inference.reference import describe, parse, prepare
from src.inference.reference_flow import front_boxes
from src.inference.reference_style import tailored
from src.inference.retouch import changes, validate_skin
from src.inference.silhouette import silhouette


def atlas(arm):
    valid, base = uv_masks(arm)
    a = np.random.default_rng(25).integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    a[base, 3] = 255
    a[~valid] = 0
    return Image.fromarray(a)


class Arms(unittest.TestCase):
    def test_slim_round_trip(self):
        skin = atlas("slim")
        big = convert_arms(skin, "slim", "classic")
        validate_skin(big, "classic")
        self.assertEqual(skin.tobytes(), convert_arms(big, "classic", "slim").tobytes())

    def test_all_uv_faces(self):
        image = atlas("classic")
        expected = get_body_parts("slim")
        result = convert_arms(image, "classic", "slim")
        validate_skin(result, "slim")
        self.assertFalse(np.asarray(result)[~uv_masks("slim")[0]].any())
        for name, part in get_body_parts().items():
            for side, box in part.faces().items():
                source = np.asarray(image.crop(box))
                dest = np.asarray(result.crop(expected[name].faces()[side]))
                if dest.shape[1] == 3:
                    self.assertEqual(source.shape[1], 4)
                    np.testing.assert_array_equal(dest[:, [0, 2]], source[:, [0, 3]])
                else:
                    np.testing.assert_array_equal(dest, source)

    def test_slim_crops(self):
        self.assertEqual(
            front_boxes("slim"), dict(head=(3, 0, 11, 8), coat=(0, 8, 14, 20), legs=(3, 20, 11, 32))
        )
        with self.assertRaises(ValueError):
            convert_arms(atlas("slim"), "slim", "other")


class Segmentation(unittest.TestCase):
    def test_gradient_and_noise(self):
        y, x = np.indices((160, 120))
        im = Image.fromarray(np.stack((x + 90, 220 - y, y + 60), axis=2).astype(np.uint8))
        im.paste("orange", (30, 20, 90, 155))
        im.paste("red", (7, 10, 12, 16))
        box, mask, method = silhouette(im)
        self.assertEqual(method, "border")
        self.assertEqual(box, (30, 20, 90, 155))
        self.assertEqual(mask.sum(), 60 * 135)

    def test_transparent_white_clothing(self):
        canvas = Image.new("RGBA", (80, 120))
        canvas.paste("white", (29, 5, 52, 105))
        canvas.paste("teal", (29, 5, 52, 24))
        self.assertEqual(silhouette(canvas)[0], (29, 5, 52, 105))
        prepared = prepare(canvas)
        self.assertEqual(prepared.info["segmentation"], "alpha")
        self.assertEqual(silhouette(prepared)[1].sum(), 23 * 100)

    def test_uncertain_scene(self):
        a = np.random.default_rng(7).integers(0, 255, (90, 120, 3), dtype=np.uint8)
        im = Image.fromarray(a)
        focused = prepare(im)
        self.assertEqual(focused.info["segmentation"], "uncertain")
        np.testing.assert_array_equal(focused, im)

    def test_recheck_preserves_explicit_clothes(self):
        im = Image.new("RGB", (120, 220), "white")
        im.paste("green", (35, 10, 85, 210))
        main = parse('{"top":"blue jacket","shoes":"boots","hair":"long red"}')
        clothing = parse('{"top":"shirt","bottom":"red skirt"}')
        face = parse('{"hair":"pink","accessory":"black glasses"}')
        with patch("src.inference.reference.query", side_effect=[main, clothing, face]):
            result = describe(None, None, im)
        self.assertEqual(result["top"], "blue jacket")
        self.assertEqual(result["bottom"], "red skirt")
        self.assertEqual(result["hair"], "long red")
        self.assertEqual(result["accessory"], "black glasses")


class Details(unittest.TestCase):
    def setUp(self):
        self.skin = atlas("classic")
        self.info = parse(
            '{"hair":"long red hair","top":"jacket","bottom":"skirt","accessory":"red glasses","shoes":"boots"}'
        )
        self.colors = dict(
            hair="#AA3520",
            face="#CF8467",
            top="#204A3F",
            inner="#DDDDDD",
            bottom="#7853AA",
            stockings="#EEEEEE",
            shoes="#442233",
        )

    def test_glasses_and_long_hair(self):
        for region in ("head", "coat", "legs"):
            out, applied = tailored(self.skin, self.info, self.colors, [region])
            self.assertEqual(applied, [region])
            self.assertGreater(changes(self.skin, out, region), 0)
            if region == "head":
                self.assertEqual(out.getpixel((41, 12)), (167, 37, 28, 255))
            if region == "coat":
                self.assertGreater(
                    block(np.asarray(out), get_body_parts(), "jacket", "back")[6, 3, 3], 0
                )

    def test_skirt_length(self):
        for detail, knee, length in (
            ("skirt", "#7853AA", 7),
            ("short skirt", "#7853AA", 4),
            ("skirt", "#FFEEDD", 4),
        ):
            out, _ = tailored(
                self.skin, dict(self.info, bottom=detail), dict(self.colors, knee=knee), ["legs"]
            )
            layer = block(np.asarray(out), get_body_parts(), "right_pants")
            self.assertEqual(int((layer[:9, :, 3] > 0).sum()), length * 4)

    def test_cap_without_visible_hair(self):
        info = dict(self.info, headwear="blue cap", hair="unknown")
        out, applied = tailored(self.skin, info, dict(self.colors, hat="#3355EE"), ["head"])
        self.assertEqual(applied, ["head"])
        self.assertEqual(out.getpixel((41, 8))[2], 252)
        self.assertEqual(
            tailored(self.skin, dict(info, headwear="mask"), self.colors, ["head"])[1], []
        )
