"""Protect personalized pixels, vote alignment and reference color extraction."""

import unittest

import numpy as np
from PIL import Image

from scripts.compare_wardrobe import parse_choices
from src.data.skin_format import get_body_parts, uv_masks
from src.inference.details import block
from src.inference.reference import parse, prepare
from src.inference.retouch import changes, region_mask, validate_skin
from src.inference.wardrobe import variants, sample


def skin(arm):
    arr = np.random.default_rng(28).integers(0, 256, (64, 64, 4), dtype=np.uint8)
    valid, base = uv_masks(arm)
    arr[base, 3] = 255
    arr[~valid, 3] = 0
    return Image.fromarray(arr)


def portrait():
    im = Image.new("RGB", (120, 300), "white")
    im.paste("#B57F50", (35, 12, 85, 61))
    im.paste("#EDE3D4", (17, 61, 103, 150))
    im.paste("#C55E21", (35, 61, 85, 150))
    im.paste("#EFE4D1", (56, 64, 65, 145))
    im.paste("#244179", (36, 150, 85, 270))
    im.paste("#1D1D1D", (36, 270, 85, 290))
    return prepare(im)


class WardrobeTests(unittest.TestCase):
    def test_colors(self):
        red = np.tile([220, 25, 35], (80, 1))
        white = np.tile([241, 229, 212], (60, 1))
        arr = np.vstack([red, white])
        self.assertEqual(sample(arr, (0, 0, 0)), tuple(red[0]))
        self.assertEqual(sample(arr, (0, 0, 0), (251, 244, 229)), tuple(white[0]))
        self.assertEqual(sample([], (60, 50, 40)), (60, 50, 40))

    def test_locks_and_sleeves(self):
        info = parse(
            '{"framing":"full","hair":"brown","top":"orange vest","inner":"white shirt","bottom":"blue jeans","shoes":"black shoes"}',
            manual=True,
        )
        for arm in ("classic", "slim"):
            original = skin(arm)
            old = original.tobytes()
            options, report = variants(original, arm, portrait(), info)
            self.assertEqual(list(options), ["coat", "full"])
            self.assertEqual(report["colors"]["sleeve"], "#EDE3D4")
            self.assertEqual(report["colors"]["top"], "#C55E21")
            self.assertGreater(changes(original, options["coat"], "coat", arm), 0)
            self.assertEqual(old, original.tobytes())
            for out in options.values():
                validate_skin(out, arm)
                cloth = block(np.array(out), get_body_parts(arm), "left_arm")
                self.assertGreater(int(cloth[4, 1, 2]), 130)
            zone = region_mask("coat", arm)
            np.testing.assert_array_equal(
                np.array(options["coat"])[zone], np.array(options["full"])[zone]
            )

    def test_unknown_items_kept(self):
        info = parse('{"framing":"portrait","hair":"black","headwear":"helmet"}', manual=True)
        options, profile = variants(skin("classic"), "classic", portrait(), info)
        self.assertEqual(options, {})
        self.assertEqual(profile["regions"], [])
        info = parse('{"framing":"portrait","hair":"black"}', manual=True)
        original = skin("slim")
        options, _ = variants(original, "slim", portrait(), info)
        self.assertEqual(list(options), ["full"])
        self.assertGreater(changes(original, options["full"], "head", "slim"), 0)

    def test_voting(self):
        answers = [dict(index=1, pick="previous"), dict(index=0, pick="restore")]
        data = dict(version="2.7", groups=[dict(label="완성본", answers=answers)])
        self.assertEqual(parse_choices(data, 2), ["restore", "previous"])
        for first in (
            dict(index=0, pick="tie"),
            dict(index=1, pick="paired"),
            dict(index=-1, pick="paired"),
        ):
            answers[1] = first
            with self.assertRaises(ValueError):
                parse_choices(data, 2)
