import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts, uv_masks
from src.inference.details import block, face_pixels, shade
from src.inference.illustration36 import accent, swatches
from src.inference.portrait32 import face
from src.inference.reference import describe, parse
from src.inference.retouch import region_mask, validate_skin


class TestIllustration(unittest.TestCase):
    def setUp(self):
        self.c = dict(
            face=(192, 145, 116),
            hair=(86, 63, 53),
            top=(51, 63, 72),
            bottom=(47, 38, 44),
            inner=(237, 221, 206),
            shoes=(74, 53, 49),
        )
        self.info = parse(
            '{"framing":"full","hair":"short","top":"coat","bottom":"pants","accessory":"none"}',
            manual=True,
        )
        self.p = get_body_parts("classic")

    def blank(self, arm="classic"):
        raw = np.zeros((64, 64, 4), dtype=np.uint8)
        raw[uv_masks(arm)[1]] = (120, 110, 97, 255)
        return raw

    def test_jaw_not_a_solid_band(self):
        for tone in ((245, 191, 151), (121, 67, 41)):
            for style in ("curly", "short", "braid", "bob", "bangs", "wavy"):
                a = self.blank()
                face(
                    a,
                    self.p,
                    dict(self.info, hair=style, accessory="no beard"),
                    dict(self.c, face=tone),
                )
                base = block(a, self.p, "head")
                np.testing.assert_array_equal(base[7, 2], base[6, 2])
                np.testing.assert_array_equal(base[7, 5], base[6, 5])
                for x in (0, 7):
                    for y in (6, 7):
                        self.assertEqual(tuple(base[y, x, :3]), shade(tone, 0.97))

    def test_explicit_beard_preserved(self):
        a = self.blank()
        face(a, self.p, dict(self.info, accessory="brown beard"), self.c)
        self.assertTrue((block(a, self.p, "head")[7, :, :3] == shade(self.c["hair"], 0.71)).all())
        self.assertEqual(block(a, self.p, "hat")[7, 0, 3], 255)

    def test_both_base_presets(self):
        for key in ("fringe", "parted"):
            a = self.blank()
            face_pixels(a, self.p, key, self.c["face"], (125, 82, 45), self.c["hair"])
            self.assertTrue((block(a, self.p, "head")[7, :, :3] == self.c["face"]).all())

    def test_no_unrequested_features(self):
        a = self.blank()
        for regs in ([], ["head", "coat", "legs"]):
            out, tags = accent(Image.fromarray(a), "classic", self.c, self.info, regs)
            np.testing.assert_array_equal(out, a)
            self.assertFalse(tags)

    def test_blindfold_only_affects_head(self):
        for arm in ("slim", "classic"):
            a = self.blank(arm)
            out, tags = accent(
                Image.fromarray(a),
                arm,
                self.c,
                dict(self.info, headwear="black blindfold"),
                ["head"],
            )
            validate_skin(out, arm)
            self.assertIn("blindfold", tags)
            mask = region_mask("head", arm)
            np.testing.assert_array_equal(np.asarray(out)[~mask], a[~mask])
            for side in ("front", "left", "right", "back"):
                self.assertTrue(
                    (
                        block(np.asarray(out), get_body_parts(arm), "hat", side)[4:6, :, 3] == 255
                    ).all()
                )

    def test_dark_tights_sample(self):
        image = Image.new("RGB", (80, 240), (242, 235, 231))
        image.paste((39, 36, 52), (0, 157, 80, 198))
        with patch(
            "src.inference.illustration36.subject", return_value=(image, np.ones((240, 80), bool))
        ):
            c = swatches(
                image,
                dict(self.info, bottom="skirt, dark tights"),
                dict(self.c, stockings=(255, 255, 255)),
            )
            self.assertEqual(c["stockings"], (39, 36, 52))

    def test_caption_recovers_once(self):
        im = Image.new("RGB", (50, 140), "white")
        im.paste("teal", (8, 2, 42, 132))
        with patch(
            "src.inference.reference.query",
            side_effect=[ValueError("empty"), self.info, self.info, self.info],
        ):
            self.assertEqual(describe(None, None, im)["hair"], "short")
        with patch("src.inference.reference.query", side_effect=ValueError("empty")) as query:
            with self.assertRaises(ValueError):
                describe(None, None, im)
            self.assertEqual(query.call_count, 2)
