"""Synthetic counterexamples for the 4.4 reconciliation pass."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.inference.auto44 import _hair, _panels, _region, _sleeves, _tie, read_design, revise


def bands():
    rgb = np.full((80, 100, 3), [38.0, 91.0, 152.0])
    rgb[:, 32:68] = [237, 235, 229]
    return rgb, np.ones((80, 100), bool)


def coat():
    return dict(outer="#EDEBE5", sleeve="#EDEBE5", top="shirt", skin="#FCD3BB")


class TestReconciliation(unittest.TestCase):
    def test_real_symmetry_vs_one_small_patch(self):
        pix, mask = bands()
        for mirrored in [False, True]:
            x = pix[:, ::-1] if mirrored else pix
            p, u, _ = _region(x, mask, 0, 1)
            d = coat()
            _panels(d, {"outer": "#265B98"}, {"top": "white coat"}, "blue coat", p, u)
            self.assertEqual(d["outer"], "#265B98")
            self.assertEqual(d["sleeve"], d["outer"])
        pix[:, 68:] = pix[:, 50:51]
        p, u, _ = _region(pix, mask, 0, 1)
        d = coat()
        _panels(d, {"outer": "#265B98"}, {"top": "white coat"}, "blue coat", p, u)
        self.assertEqual(d, coat())

    def test_hat_and_skin_excluded_from_hair(self):
        pix, mask = bands()
        pix[:] = [69, 83, 173]
        pix[:14] = [227, 137, 64]
        pix[22:, 23:77] = [252, 211, 187]
        d = dict(coat(), hair="#E38940", wear="none", beard=False)
        _hair(d, {"headwear": "orange hat", "hair": "blue curls"}, {}, pix, mask, 0.57)
        self.assertEqual(d["hair"], "#4553AD")
        d.update(hair="#E38940", wear="hood")
        _hair(d, {"headwear": "orange hat", "hair": "blue curls"}, {}, pix, mask, 0.57)
        self.assertEqual(d["hair"], "#E38940")

    def test_tie_requires_positive_support(self):
        pix, mask = bands()
        pix[:28, 48:52] = [183, 34, 32]
        p, u, t = _region(pix, mask, 0, 1)
        for accessory, reply, detail, found in [
            ("red tie", "Yes", "red scarf", True),
            ("bow tie", "Yes", "white shirt", False),
            ("none", "Yes", "shirt with brown straps", False),
            ("necktie", "No", "shirt", False),
            ("none", "Yes", "red tie", True),
        ]:
            d = {"tie": "#B72220"}
            _tie(
                d, dict(accessory=accessory, top="shirt", inner=""), {"tie": reply}, detail, p, u, t
            )
            self.assertEqual(bool(d["tie"]), found)

    def test_two_elbows_and_rolled_sleeves(self):
        pix, mask = bands()
        for both in (False, True):
            pix[30:74, :18] = [252, 211, 187]
            if both:
                pix[30:74, 82:] = [252, 211, 187]
            d = dict(coat(), outer="#265B98")
            p, u, t = _region(pix, mask, 0, 1)
            _sleeves(d, dict(framing="full", top="blue shirt"), {"arms": "A."}, "", p, u, t)
            self.assertEqual(d["top"] == "tee", both)
        d = dict(coat(), top="tee")
        _sleeves(d, dict(framing="full", top="shirt"), {}, "rolled-up sleeves", p, u, t)
        self.assertEqual(d["top"], "shirt")

    def test_uncertain_and_empty_bands(self):
        d = coat()
        self.assertEqual(revise(None, d, dict(description={}, segmentation="uncertain")), d)
        self.assertEqual(revise(None, d, dict(description={"framing": "portrait"})), d)
        pix, mask = bands()
        p, u, t = _region(pix, mask & False, 0, 0.6)
        self.assertEqual(p.shape, (0, 3))
        self.assertEqual(len(u) + len(t), 0)

    def test_same_extraction_for_both_algorithms(self):
        im = Image.new("RGB", (80, 100), "black")
        im.paste("blue", (10, 15, 60, 70))
        im.filename = "do-not-use.png"
        original = coat()
        with patch(
            "src.inference.auto44.read42",
            return_value=(original, {"description": {"framing": "portrait"}}),
        ) as read:
            d, a = read_design(im, None)
            read.assert_called_once()
            self.assertEqual(a["reader"], "4.4")
            self.assertEqual(a["changes44"], {})
            self.assertEqual(d, original)
