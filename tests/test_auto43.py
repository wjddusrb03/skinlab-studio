"""Synthetic occlusions, text conflicts and the production adapter for 4.3."""

import unittest
from unittest.mock import patch

from PIL import Image

from src.inference.auto43 import read_design, reconcile
from src.inference.reference import prepare


def picture():
    im = Image.new("RGBA", (160, 420))
    im.paste("#af9978", (60, 2, 101, 65))
    im.paste("#302938", (23, 65, 137, 186))
    im.paste("#cca78c", (36, 186, 124, 416))
    return im


BASE = dict(
    outer="#fdf5f4",
    sleeve="#fdf5f4",
    legs="jeans",
    top="knit",
    cloth="#b3b294",
    tights=None,
    high_collar=True,
    long_skirt=False,
)


def audit(upper="black dress", lower="white tights", detail="unknown", framing="full"):
    return dict(
        segmentation="alpha",
        description=dict(framing=framing, top=upper, bottom=lower),
        focus=dict(lower=detail),
    )


class TestGarments(unittest.TestCase):
    def setUp(self):
        self.im = prepare(picture())

    def test_one_piece_over_stockings(self):
        result = reconcile(self.im, BASE, audit())
        self.assertEqual(result["outer"], "#302938")
        self.assertEqual(result["outer"], result["sleeve"])
        self.assertEqual(result["legs"], "pleats")
        self.assertEqual(result["cloth"], result["outer"])
        self.assertIsNotNone(result["tights"])
        self.assertEqual(BASE["legs"], "jeans")

    def test_lower_evidence(self):
        for top, bottom, extra in [
            ("dress shirt", "unknown", "unknown"),
            ("dress shoes", "unknown", "unknown"),
            ("black dress", "black jeans", "unknown"),
            ("red top", "pants", "no skirt"),
        ]:
            d = reconcile(self.im, BASE, audit(top, bottom, extra))
            self.assertEqual(d["legs"], "jeans")
        self.assertEqual(
            reconcile(self.im, BASE, audit("top", "tights", "blue skirt"))["legs"], "pleats"
        )

    def test_upper_only_and_low_confidence(self):
        for state in [audit(framing="portrait"), dict(audit(), segmentation="uncertain")]:
            self.assertEqual(reconcile(self.im, BASE, state), BASE)
        self.assertEqual(reconcile(self.im, BASE, audit(framing="upper"))["legs"], "jeans")

    def test_sleeves(self):
        d = reconcile(self.im, BASE, audit("black tank top"))
        self.assertFalse(d["high_collar"])
        self.assertEqual(d["top"], "tee")
        for top in ["jacket over a tank top", "long sleeve blouse", "sleeveless coat"]:
            self.assertEqual(reconcile(self.im, BASE, audit(top))["top"], "knit")

    def test_preserve_contrast_and_ignore_trim(self):
        old = dict(BASE, top="varsity", sleeve="#FF0000")
        d = reconcile(self.im, old, audit("black jacket"))
        self.assertEqual(d["sleeve"], old["sleeve"])
        for top in ["jacket with black trim", "black and white striped", "unknown"]:
            d = reconcile(self.im, old, audit(top))
            self.assertEqual(d["outer"], "#FDF5F4")

    def test_small_badge_cannot_decide_body(self):
        im = picture()
        im.paste("#FDF5F4", (23, 65, 137, 186))
        im.paste("#302938", (70, 92, 86, 107))
        self.assertEqual(reconcile(prepare(im), BASE, audit())["outer"], "#FDF5F4")

    def test_live_and_replay_match(self):
        with patch("src.inference.auto43.read42", return_value=(BASE, audit())) as read:
            d, a = read_design(picture(), None)
            read.assert_called_once()
            self.assertEqual(d, reconcile(self.im, BASE, audit()))
            self.assertEqual(a["reader"], "4.3")
            self.assertIn("legs", a["revisions"])
