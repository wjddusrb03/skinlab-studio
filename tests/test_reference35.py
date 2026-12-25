import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.inference.reference35 import measurements


class TestRef35(unittest.TestCase):
    def setUp(self):
        self.ground = (245, 226, 197)
        self.blue = (55, 117, 174)
        self.info = dict(
            framing="full", hair="brown", headwear="none", top="stripe sweater", bottom="blue jeans"
        )
        self.colors = dict(top=self.blue, stripe=self.ground, hair=(43, 32, 21))
        self.art = np.full((400, 100, 3), self.ground, np.uint8)
        self.art[110:132] = self.blue

    def read(self):
        image = Image.fromarray(self.art)
        with patch(
            "src.inference.reference35.subject",
            return_value=(image, np.ones(self.art.shape[:2], bool)),
        ):
            return measurements(image, self.info, self.colors)

    def test_single_band_and_inverse(self):
        c, m = self.read()
        self.assertEqual((c["top"], c["stripe"]), (self.ground, self.blue))
        self.assertEqual(self.colors["top"], self.blue)
        self.assertEqual(m["band"], [4, 2])
        self.colors = c
        self.assertEqual(self.read(), (c, m))

    def test_multiple_bands_do_not_swap(self):
        self.art[144:152] = self.blue
        self.assertEqual(self.read(), (self.colors, {}))

    def test_unsupported_views(self):
        image = Image.fromarray(self.art)
        for frame in ["portrait", "upper", "full"]:
            if frame == "full":
                image.info["segmentation"] = "uncertain"
            with patch("src.inference.reference35.subject") as extract:
                self.assertEqual(
                    measurements(image, dict(self.info, framing=frame), self.colors),
                    (self.colors, {}),
                )
                extract.assert_not_called()
        self.art = self.art[:110]
        self.assertEqual(self.read(), (self.colors, {}))

    def test_coat_needs_consistent_hem(self):
        self.info.update(top="green coat", bottom="black trousers")
        top = (33, 72, 44)
        self.colors = dict(top=top, bottom=top, hair=(42, 37, 24))
        self.art[80:288] = top
        self.art[288:360] = (47, 45, 42)
        c, m = self.read()
        self.assertEqual(m["coat_rows"], 5)
        self.assertEqual(c["bottom"], (47, 45, 42))
        self.art[180:244] = (47, 45, 42)
        self.assertEqual(self.read(), (self.colors, {}))

    def test_beret_only_changes_hat(self):
        self.info.update(top="cardigan", headwear="purple beret")
        self.colors["hat"] = self.colors["hair"]
        self.art[:22] = (207, 163, 195)
        c, _ = self.read()
        self.assertEqual(c["hair"], self.colors["hair"])
        self.assertEqual(c["hat"], (207, 163, 195))

    def test_skirt_and_socks_need_exposed_calf(self):
        face = (222, 157, 121)
        self.info.update(top="cardigan", bottom="blue pleated skirt")
        self.colors.update(bottom=self.blue, stockings=self.blue, face=face)
        self.art[320:342] = face
        c, m = self.read()
        self.assertTrue(m["calf"])
        self.assertEqual(c["stockings"], self.ground)
        self.art[320:342] = self.blue
        self.assertEqual(self.read(), (self.colors, {}))
