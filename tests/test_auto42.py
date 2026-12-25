"""4.2 regression tests use generated swatches, without a GPU or personal data."""

from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.inference.auto42 import compose, read_design, _patch, _ankle_length
from src.inference.brief_read import to_design
from src.inference.details import block
from src.inference.reference import prepare
from src.inference.stitch42 import BADGES, FRINGES
from src.inference.tailoring import PARTS, build, check_skin


def sample():
    im = Image.new("RGB", (100, 260), "white")
    im.paste("#273256", (32, 0, 67, 18))
    im.paste("#efc7a2", (32, 18, 67, 40))
    im.paste("#254886", (14, 40, 86, 121))
    im.paste("#e6dfd0", (22, 121, 78, 240))
    im.paste("#262732", (22, 240, 78, 259))
    return im


INFO = dict(
    framing="full",
    hair="dark blue, short",
    headwear="none",
    eyes="brown",
    top="blue shirt",
    inner="unknown",
    bottom="cream pants",
    shoes="black shoes",
    accessory="none",
)
FOCUS = dict(
    band="No",
    specs="No",
    tie="No",
    tied="None",
    arms="B",
    detail="Blue shirt",
    cut="short hair",
    iris="Unknown",
    feet_style="dress shoes",
    lower="trousers",
)
AUDIT = dict(focus=FOCUS, segmentation="border")


class TestAutomatic(unittest.TestCase):
    def setUp(self):
        self.im = prepare(sample())
        self.d = compose(self.im, INFO, AUDIT)

    def test_image_only_on_changed_filename_and_metadata(self):
        def analyze(im, **opts):
            self.assertTrue(opts["focused"])
            opts["audit"].update(focus=FOCUS)
            return INFO

        a, b = sample(), sample()
        a.filename = "red-braid-with-glasses.png"
        b.filename = "test2.jpg"
        b.info["description"] = "necktie"
        with patch("src.inference.auto42.analyze", side_effect=analyze):
            left = read_design(a, None)[0]
            self.assertEqual(left, read_design(b, None)[0])
            self.assertEqual(left["version"], "4.2")
            self.assertEqual(left["wear"], "none")
            self.assertIsNone(left["tie"])
            b.paste("#42B692", (14, 40, 86, 121))
            self.assertNotEqual(left["outer"], read_design(b, None)[0]["outer"])

    def test_legacy_fallback(self):
        for info, audit in [
            (INFO, {}),
            (INFO, dict(AUDIT, segmentation="uncertain")),
            (dict(INFO, framing="portrait"), {}),
            (dict(INFO, framing="upper"), dict(focus={"feet": "No"})),
        ]:
            self.assertEqual(compose(self.im, info, audit), to_design(self.im, info, audit))

    def test_band_requires_second_cue(self):
        a = dict(AUDIT, focus=dict(FOCUS, band="Yes."))
        self.assertNotEqual(compose(self.im, INFO, a)["wear"], "band")
        a["regions"] = {"eyes": {"detail": {"cover": "blindfold"}}}
        self.assertEqual(compose(self.im, INFO, a)["wear"], "band")

    def test_incomplete_read_or_portrait_does_not_imply_full_figure(self):
        for frame, answers in [("full", {"tie": "Yes"}), ("portrait", dict(FOCUS, feet="Yes"))]:
            d = compose(self.im, dict(INFO, framing=frame), dict(AUDIT, focus=answers))
            self.assertEqual(d["version"], "4.1")

    def test_knot_and_spike_shell_seams(self):
        knot = np.array(build(dict(self.d, fringe="knot")))
        spikes = np.array(build(dict(self.d, fringe="spikes")))
        self.assertTrue(block(spikes, PARTS, "hat", "top")[:, :, 3].all())
        for side in ("left", "right"):
            self.assertFalse(block(knot, PARTS, "hat", side)[0, :, 3].any())
        self.assertTrue(block(knot, PARTS, "hat", "top")[:3, 3:5, 3].all())

    def test_tie_and_scarf(self):
        a = dict(AUDIT, focus=dict(FOCUS, tie="Yes", detail="White tie with two gold buttons."))
        d = compose(self.im, INFO, a)
        self.assertIsNotNone(d["tie"])
        self.assertTrue(d["double_buttons"])
        no = compose(self.im, dict(INFO, accessory="red scarf"), a)
        self.assertIsNone(no["tie"])
        self.assertIsNone(
            compose(self.im, INFO, dict(AUDIT, focus=dict(FOCUS, detail="No tie.")))["tie"]
        )

    def test_patches_use_image_coordinates(self):
        y, x = np.indices((300, 100))
        img = np.full((300, 100, 3), [40, 91, 155], float)
        img[70:74, 81:85] = [176, 34, 36]

        def where(im):
            return _patch(im, np.ones(x.shape, bool), x / 100, y / 300, 0.5, (40, 91, 155))[0]

        self.assertEqual(where(img), "sleeve_left")
        self.assertEqual(where(img[:, ::-1]), "sleeve_right")
        img[70:100, 15:90] = [176, 34, 36]
        self.assertEqual(where(img), "none")

    def test_hem_requires_continuous_silhouette(self):
        mask = np.ones((100, 100), bool)
        self.assertTrue(_ankle_length(mask))
        mask[65:, 42:58] = False
        self.assertFalse(_ankle_length(mask))

    def test_combinations(self):
        for fringe, wear in product(FRINGES, ["band", "specs", "none"]):
            d = dict(self.d, fringe=fringe, wear=wear)
            with self.subTest(fringe=fringe, wear=wear):
                self.assertEqual(build(d).size, (64, 64))
        for badge, top in product(BADGES, ["tee", "hoodie", "shirt", "knit", "jacket"]):
            d = dict(
                self.d,
                top=top,
                high_collar=top == "knit",
                double_buttons=top != "knit",
                badge=badge,
                badge_ink=None if badge == "none" else "#C53F31",
                pockets=True,
                tie="#2A2548" if top in ["shirt", "jacket"] else None,
            )
            with self.subTest(badge=badge, top=top):
                self.assertEqual(check_skin(build(d), d)["base_gaps"], 0)
        for footwear in ("sneakers", "loafers", "boots"):
            d = dict(self.d, legs="pleats", long_skirt=True, footwear=footwear)
            check_skin(build(d), d)

    def test_can_move_motifs_independently(self):
        d = dict(self.d, fringe="braid", tie="#ba3324")
        other = dict(d, tie="#3a8a8a")
        a, b = np.array(build(d)), np.array(build(other))
        self.assertFalse(np.array_equal(block(a, PARTS, "jacket"), block(b, PARTS, "jacket")))
        np.testing.assert_array_equal(
            block(a, PARTS, "jacket", "back"), block(b, PARTS, "jacket", "back")
        )
        np.testing.assert_array_equal(block(a, PARTS, "head"), block(b, PARTS, "head"))

    def test_invalid_data(self):
        for update in [
            dict(name="test"),
            dict(tie="brown"),
            dict(fringe="other"),
            dict(badge="sleeve_right"),
            dict(hood_ink=1),
            dict(long_skirt=True),
            dict(high_collar=True),
            dict(pockets="true"),
        ]:
            with self.assertRaises(ValueError):
                build(dict(self.d, **update))
