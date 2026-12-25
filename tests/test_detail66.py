from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from scripts.cutout65 import generate
from src.inference.garment66 import bands, bib, inspect, lettering, kit
from src.inference.matte66 import improve, reflection, gaps
from src.inference.numbers66 import classify, read_patch, enhance
from src.inference.tailor66 import DIGITS, print_kit
from src.inference.stitch42 import Canvas


class ChestTests(TestCase):
    def test_require_strict_digits_and_agreement(self):
        from src.inference.chest66 import resolve

        for pair in (("7", "2"), (None, None), ("123", "123"), ("4a", "4a")):
            self.assertEqual(resolve({}, {}, dict(votes=pair)), {})

    def test_reject_old_pattern_when_large_print_confirmed(self):
        from src.inference.chest66 import resolve

        task = dict(outer="#244884")
        source = dict(stripes={"light": "#FFFFFF"}, shorts={"pads": {}})
        resolved = resolve(task, source, dict(votes=["36", "36"], ink="#FFDE80", base="#324990"))
        self.assertNotIn("stripes", resolved)
        self.assertIn("shorts", resolved)
        self.assertIn("stripes", source)
        self.assertEqual(resolved["print"]["number"], "36")

    def test_preserve_existing_number(self):
        from src.inference.chest66 import examine

        self.assertIsNone(examine(None, {"framing": "full"}, {"print": {"number": "68"}}))

    def test_sleeveless_guard(self):
        from src.inference.layers66 import reinforced

        self.assertEqual(
            reinforced(None, {}, dict(framing="full", top="sleeveless overalls"), {}), {}
        )


class AlphaTests(TestCase):
    def test_original_alpha_never_inferred(self):
        original = Image.new("RGBA", (140, 200), (20, 70, 80, 0))
        ImageDraw.Draw(original).rectangle((20, 15, 100, 170), fill=(215, 200, 180, 255))
        with (
            TemporaryDirectory() as folder,
            patch("src.inference.matte66.skeleton", side_effect=AssertionError),
        ):
            target = Path(folder) / "case"
            rec = generate(original, target, only=True, mode="detail")
            self.assertEqual(rec["cutout"]["strategy"], "alpha")
            with ZipFile(target / "result.zip") as z:
                self.assertEqual(set(z.namelist()), {"cutout.png", "review.json"})
            self.assertEqual(Image.open(target / "cutout.png").tobytes(), original.tobytes())

    def test_uncertain_recovery_is_visible(self):
        original = Image.new("RGBA", (95, 180), "blue")
        with patch("src.inference.matte66.predict", return_value=np.zeros((150, 150), np.float32)):
            cut, meta = improve(original, dict(strategy="fallback", warning="failed"))
        self.assertEqual(meta["strategy"], "fallback")
        self.assertEqual(meta["warning"], "failed")
        self.assertEqual(cut.tobytes(), original.tobytes())

    def test_uniform_pants_are_not_cut(self):
        p = np.zeros((23, 2))
        p[11:17] = [[40, 50], [90, 50], [40, 150], [90, 150], [40, 260], [90, 260]]
        a = np.full((300, 130), 255, np.uint8)
        original = np.full((300, 130, 3), 33, np.uint8)
        a[120:222, 60:70] = 132
        before = a.copy()
        gaps(a, original, p)
        np.testing.assert_array_equal(a, before)
        original[120:222, 60:70] = 201
        gaps(a, original, p)
        self.assertLess(a[151, 63], 25)
        self.assertEqual(a[151, 49], 255)

    def test_uncertain_toe_does_not_crop(self):
        p = np.zeros((23, 2))
        p[17:22, 1] = 266
        base = np.zeros((300, 140, 3), np.uint8) + 150
        base[268] = 41
        a = np.full((300, 140), 255, np.uint8)
        reflection(a, base, p, np.zeros(23))
        self.assertTrue((a == 255).all())
        reflection(a, base, p, np.ones(23))
        self.assertEqual(a[295, 33], 0)
        self.assertEqual(a[265, 33], 255)


class ClothTests(TestCase):
    def test_horizontal_requires_repeats(self):
        shirt = np.full((100, 100, 3), 220.0)
        shirt[(np.arange(100) // 8) % 2 == 0] = 22
        self.assertTrue(bands(shirt))
        self.assertFalse(bands(shirt.transpose(1, 0, 2)))
        shirt[:50] = 22
        shirt[50:] = 220
        self.assertFalse(bands(shirt))

    def test_bib_needs_straps(self):
        d = dict(outer="#EEEEEE", skin="#BB8551", cloth="#112233")
        shirt = np.full((100, 100, 3), 233.0)
        shirt[28:, 17:83] = [17, 34, 51]
        self.assertFalse(bib(shirt, d, "overalls"))
        shirt[:30, 12:22] = shirt[:30, 78:88] = [17, 34, 51]
        self.assertEqual(bib(shirt, d, "overalls")["canvas"], "#112233")
        self.assertFalse(bib(shirt, d, "jacket and scarf"))

    def test_number_caption_alone_is_insufficient(self):
        shirt = np.zeros((100, 100, 3))
        self.assertFalse(lettering(shirt, [0] * 3, "jersey number 23"))
        shirt[20:46, 37:44] = 240
        self.assertFalse(lettering(shirt, [0] * 3, "overcoat number 23"))
        self.assertEqual(lettering(shirt, [0] * 3, "jersey number 23")["number"], "23")

    def test_short_kit_requires_visible_legs(self):
        p = np.zeros((23, 2))
        self.assertIsNone(kit(p, np.ones(23), lambda *_: np.zeros(3), [251, 205, 171], "shorts"))

    def test_bust_skips_leg_and_chest_measurement(self):
        self.assertEqual(inspect(None, {}, dict(framing="portrait")), {})

    def test_local_templates_all_digits(self):
        for digit, pat in enumerate(DIGITS):
            cells = np.array([list(row) for row in pat.split()]) == "1"
            self.assertEqual(classify(cells)[0], str(digit))
        self.assertIsNone(read_patch(np.zeros((112, 112, 3))))

    def test_number_support_and_conflict(self):
        vote = dict(number="37", ink="#FFFFFF", error=0.07, gap=0.13)
        desc = dict(framing="full", top="volleyball jersey")
        with patch("src.inference.numbers66.read", return_value=vote):
            detail, meta = enhance(None, desc, {})
            self.assertEqual(detail["print"]["number"], "37")
            other = dict(print=dict(number="87"))
            output, result = enhance(None, desc, other)
            self.assertEqual(output, other)
            self.assertEqual(result["status"], "conflict")
            self.assertEqual(enhance(None, dict(framing="full", top="sweater"), {}), ({}, None))

    def test_number_does_not_write_back_or_gloves(self):
        d = dict(
            hair="#222222",
            outer="#212632",
            cloth="#334455",
            shoe="#112233",
            skin="#CCCBAA",
            iris="#567890",
        )
        for num in ("0", "11", "42", "99"):
            c = Canvas(Image.new("RGBA", (64, 64), "red"), d)
            print_kit(c, dict(print=dict(number=num, ink="#FFFFFF")))
            self.assertTrue((c.tile("body", "back")[:, :, 1] == 0).all())
            self.assertTrue((c.tile("body", "front")[:, :, 1] == 255).any())
            self.assertTrue((c.tile("right_arm")[:, :, 1] == 0).all())
        with self.assertRaises(ValueError):
            print_kit(c, dict(print=dict(number="100", ink="#FFFFFF")))
