from unittest import TestCase

import numpy as np

from src.inference.pilot58 import (
    sports_bands,
    crossed_fingers,
    folded_lining,
    bilateral_gloves,
    exposed,
    refine,
    paint,
    dark_strap,
)
from src.inference.atelier58 import build
from tests.test_auto55 import dressed, arm
from tests.test_auto56 import sample


class FollowupTests(TestCase):
    def setUp(self):
        self.color = "#D49868"
        self.p = np.full((140, 120, 3), [212, 152, 104], float)
        self.mask = np.ones((140, 120), bool)
        self.arms = {
            s: np.array([[x, 10], [x, 50], [x, 100]], float)
            for s, x in (("left", 90), ("right", 30))
        }

    def test_recover_isolated_white_band(self):
        self.p[91:102] = 245
        self.mask[91:102] = False
        self.assertEqual(len(sports_bands(self.p, self.mask, self.arms, self.color)), 2)
        self.p[91:102] = 255
        self.assertIsNone(sports_bands(self.p, self.mask, self.arms, self.color))

    def test_missing_anchor_rejects(self):
        self.p[91:102] = 235
        self.p[104:] = 250
        self.assertIsNone(sports_bands(self.p, self.mask, self.arms, self.color))
        self.assertIsNone(sports_bands(self.p, ~self.mask, self.arms, self.color))

    def test_cross_requires_both_patches_and_skin(self):
        self.p[28:46, 19:41] = 233
        self.p[28:46, 80:101] = 230
        self.assertIsNone(crossed_fingers(self.p, self.mask, self.arms, self.color))
        self.arms["left"][2] = [45, 56]
        self.arms["right"][2] = [75, 56]
        self.assertEqual(len(crossed_fingers(self.p, self.mask, self.arms, self.color)), 2)
        self.p[28:46, 19:41] = 0
        self.assertIsNone(crossed_fingers(self.p, self.mask, self.arms, self.color))
        self.p[:] = 233
        self.assertIsNone(crossed_fingers(self.p, self.mask, self.arms, self.color))

    def test_strap_is_local(self):
        self.p[96:104] = 65
        self.assertIsNotNone(dark_strap(self.p, self.mask, self.arms["left"], self.color))
        self.p[80:120] = 65
        self.assertIsNone(dark_strap(self.p, self.mask, self.arms["left"], self.color))

    def test_fold_requires_contrast_and_support(self):
        d, m, lines = sample()
        d.update(outer="#686BBD", finishing={}, accents={})
        hands = {s: arm("ttttwsssss", "s") for s in lines}
        for p in lines.values():
            p["forearm"] = 0.9
        self.assertIsNotNone(folded_lining(d, hands, lines, "rolled sleeves"))
        self.assertIsNone(folded_lining(d, hands, lines, "short sleeve"))
        hands["left"]["reliable"] = False
        self.assertIsNone(folded_lining(d, hands, lines, "rolled sleeves"))

    def test_glove_requires_covered_palm(self):
        d, m, lines = sample("w")
        d["arm_length"] = "long"
        self.assertIsNotNone(bilateral_gloves(d, m["measurements"], lines))
        m["measurements"]["right"] = arm("tttttttttt", "s")
        self.assertIsNone(bilateral_gloves(d, m["measurements"], lines))

    def test_socks_and_missing_foreground(self):
        self.assertTrue(exposed(self.p, self.mask, self.color))
        self.assertFalse(exposed(self.p, ~self.mask, self.color))
        self.p[120:] = 230
        self.assertFalse(exposed(self.p, self.mask, self.color))

    def test_fallback_is_exact(self):
        d = dict(dressed(None), version="5.8", accents={}, finishing={}, tailoring={})
        old, marks = refine(None, d, {}, None, {})
        self.assertIs(old, d)
        self.assertEqual(paint(d, marks).tobytes(), build(d).tobytes())
