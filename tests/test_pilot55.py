from unittest import TestCase
import numpy as np
from src.inference.pilot55 import band, paint, refine
from src.inference.atelier55 import build
from src.inference.stitch42 import Canvas
from tests.test_auto54 import design
from tests.test_auto55 import dressed


class WristStudy(TestCase):
    def setUp(self):
        self.rgb = np.full((200, 100, 3), (225, 175, 132), float)
        self.mask = np.ones(self.rgb.shape[:2], bool)
        self.joints = [[35, 5], [35, 30], [35, 130]]

    def test_strip_and_borders(self):
        self.assertIsNone(band(self.rgb, self.mask, self.joints))
        self.rgb[125:137] = (96, 60, 35)
        self.assertEqual(band(self.rgb, self.mask, self.joints).lower(), "#603c23")
        self.mask[120:140] = False
        self.assertIsNone(band(self.rgb, self.mask, self.joints))
        self.assertIsNone(band(self.rgb, self.mask, [[35, 5], [3, 30], [3, 130]]))

    def test_sleeve_not_watch(self):
        self.rgb[:135] = (30, 30, 60)
        self.assertIsNone(band(self.rgb, self.mask, self.joints))

    def test_identity(self):
        d = design()
        self.assertEqual(refine(None, d, {}, {}, dict(measurements={})), (d, {}))
        self.assertEqual(paint(d, {}).tobytes(), build(d).tobytes())

    def test_watch_does_not_add_other_hand(self):
        d = dressed()
        a = Canvas(paint(d, {"strap": "left"}), d)
        b = Canvas(build(d), d)
        self.assertTrue(
            np.array_equal(a.tile("right_sleeve", "right"), b.tile("right_sleeve", "right"))
        )
        self.assertFalse(
            np.array_equal(a.tile("left_sleeve", "left"), b.tile("left_sleeve", "left"))
        )

    def test_piping_does_not_replace_wrist(self):
        d = dressed()
        a = Canvas(paint(d, {"piping": True}), d)
        b = Canvas(build(d), d)
        self.assertTrue(np.array_equal(a.tile("left_sleeve")[8:], b.tile("left_sleeve")[8:]))
        self.assertFalse(np.array_equal(a.tile("left_sleeve")[:4], b.tile("left_sleeve")[:4]))
