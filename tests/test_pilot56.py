from unittest import TestCase
import numpy as np
from src.inference.pilot56 import paint, refine, white_at_wrist, inner_fold, white_neck
from src.inference.stitch42 import Canvas
from src.inference.atelier56 import build
from tests.test_auto55 import dressed, arm


class Study(TestCase):
    def setUp(self):
        self.pixels = np.full((120, 100, 3), [128, 64, 50], float)
        self.mask = np.ones((120, 100), bool)

    def test_wrist_mask_and_spot(self):
        p = np.array([[50, 2], [50, 23], [50, 87]])
        self.pixels[75:85, 45:62] = (242, 244, 243)
        self.assertEqual(white_at_wrist(self.pixels, self.mask, p).lower(), "#f2f4f3")
        self.mask[74:88] = False
        self.assertIsNone(white_at_wrist(self.pixels, self.mask, p))
        self.mask[:] = True
        self.pixels[75:85, 45:62] = (242, 209, 191)
        self.assertIsNone(white_at_wrist(self.pixels, self.mask, p))

    def test_both_cuffs_and_skin(self):
        obs = {s: arm("ttttwsssss", "s") for s in ("left", "right")}
        self.assertEqual(inner_fold(obs, "#28352B"), "#EEEEEF")
        self.assertIsNone(inner_fold(obs, "#EEEEEF"))
        obs["left"]["arm"][4]["ink"] = "#555555"
        self.assertIsNone(inner_fold(obs, "#28352B"))

    def test_neck_needs_two_wings_and_tail(self):
        self.pixels[45:54, 36:63] = 239
        self.assertIsNone(white_neck(self.pixels, self.mask, (50, 50), 80))
        self.pixels[54:72, 49:51] = 239
        self.assertIsNotNone(white_neck(self.pixels, self.mask, (50, 50), 80))
        self.mask[:, 10:48] = False
        self.assertIsNone(white_neck(self.pixels, self.mask, (50, 50), 80))

    def test_binding_leaves_bands(self):
        d = dressed("band", "band", bare=True)
        first = Canvas(build(d), d)
        second = Canvas(paint(d, dict(binding="#345678")), d)
        for side in ("left", "right"):
            for part in ("_arm", "_sleeve"):
                for face in ("left", "right", "front", "back", "bottom", "top"):
                    self.assertTrue(
                        np.array_equal(
                            first.tile(side + part, face), second.tile(side + part, face)
                        )
                    )
        self.assertFalse(np.array_equal(first.tile("body"), second.tile("body")))

    def test_identity(self):
        d = dressed("long")
        self.assertEqual(refine(None, d, {}, None, {}), (d, {}))
        self.assertEqual(paint(d, {}).tobytes(), build(d).tobytes())
