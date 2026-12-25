from unittest import TestCase

import numpy as np
from src.inference.pilot57 import crossed_palms, light_patch, long_cuff, band_color, stripes, paint
from src.inference.atelier57 import build
from tests.test_auto55 import arm, dressed


class DetailStudy(TestCase):
    def setUp(self):
        self.rgb = np.full((100, 100, 3), [192, 145, 112], dtype=float)
        self.mask = np.ones((100, 100), dtype=bool)

    def test_crossing_needs_two_light_patches(self):
        limbs = {
            "left": np.array([[75, 10], [75, 65], [32, 50]]),
            "right": np.array([[25, 10], [25, 65], [60, 48]]),
        }
        self.rgb[33:54, 14:37] = 232
        self.assertIsNone(crossed_palms(self.rgb, self.mask, limbs))
        self.rgb[33:54, 64:87] = 240
        self.assertEqual(
            crossed_palms(self.rgb, self.mask, limbs), {"left": "#E8E8E8", "right": "#F0F0F0"}
        )
        limbs["left"][2] = [80, 69]
        self.assertIsNone(crossed_palms(self.rgb, self.mask, limbs))

    def test_transparency_and_small_scale(self):
        self.rgb[:] = 253
        self.assertIsNone(light_patch(self.rgb, ~self.mask, [35, 26], 12))
        self.assertIsNone(light_patch(self.rgb, self.mask, [35, 26], 1))
        self.assertIsNone(light_patch(self.rgb, self.mask, [-35, 26], 5))

    def test_glove_length(self):
        pose = np.array([[75, 10], [75, 65], [75, 15]])
        self.rgb[:23] = 238
        self.assertIsNone(long_cuff(self.rgb, self.mask, pose))
        self.rgb[:70] = 238
        self.assertEqual(long_cuff(self.rgb, self.mask, pose), "#EEEEEE")

    def test_wristband_not_glove(self):
        a = {s: arm("ssssssssww", "s") for s in ("left", "right")}
        self.assertEqual(band_color(a), {"left": "#EEEEEF", "right": "#EEEEEF"})
        a["left"] = arm("ssssssssww", "w")
        self.assertIsNone(band_color(a))

    def test_stripes_on_both_edges_only(self):
        self.rgb[:, 3:5] = 222
        self.assertFalse(stripes(self.rgb, self.mask))
        self.rgb[:, 95:98] = 222
        self.assertTrue(stripes(self.rgb, self.mask))
        self.rgb[:] = 222
        self.assertFalse(stripes(self.rgb, self.mask))

    def test_no_change_for_empty_marks(self):
        d = dressed(None)
        self.assertEqual(paint(d, {}).tobytes(), build(d).tobytes())
