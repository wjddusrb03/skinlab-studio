"""Wardrobe coverage, prior ballot imports and visibility checks."""

import unittest

import numpy as np
from PIL import Image

from scripts.build_dual import read_picks
from scripts.pack_dual import page
from src.data.skin_format import uv_masks
from src.inference.mixes import mixes
from src.inference.retouch import changes, region_mask


def sample(arm, *areas):
    valid, base = uv_masks(arm)
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[valid, 3] = 70
    a[base, 3] = 255
    for k in areas:
        a[region_mask(k, arm), 0] = 250
    return Image.fromarray(a)


class Combinations(unittest.TestCase):
    def test_mixed_pixels(self):
        for arm in ("classic", "slim"):
            original = sample(arm)
            full = sample(arm, "legs", "head")
            variants, counts = mixes(original, full, arm)
            self.assertEqual(list(variants), ["coat", "head", "legs", "full"])
            for area in ("head", "legs"):
                self.assertEqual(variants[area].tobytes(), sample(arm, area).tobytes())
                self.assertEqual(changes(original, variants[area], area, arm), counts[area])
            self.assertEqual(original.tobytes(), variants["coat"].tobytes())
            self.assertEqual(full.tobytes(), variants["full"].tobytes())

    def test_reject_torso_and_collapse_duplicates(self):
        for arm in ("classic", "slim"):
            a = sample(arm)
            with self.assertRaises(ValueError):
                mixes(a, sample(arm, "coat", "head"), arm)
            self.assertEqual(list(mixes(a, a, arm)[0]), ["coat"])
            for area in ("head", "legs"):
                opts, counts = mixes(a, sample(arm, area), arm)
                self.assertEqual(list(opts), ["coat", "full"])
                self.assertTrue(counts[area])
                self.assertEqual(min(counts.values()), 0)

    def test_order_and_id(self):
        rows = [dict(index=1, pick="tie"), dict(index=0, pick="full")]
        data = dict(
            version="2.8", dataset="foo", groups=[dict(label="옷과 얼굴 비교", answers=rows)]
        )
        self.assertEqual(read_picks(data, "foo", 2), ["full", "tie"])
        for key, count in (("bar", 2), ("foo", 3)):
            with self.assertRaises(ValueError):
                read_picks(data, key, count)
        rows[1]["index"] = 1
        with self.assertRaises(ValueError):
            read_picks(data, "foo", 2)

    def test_page_needs_a_choice(self):
        with self.assertRaises(ValueError):
            page([dict(items={"coat": {}})])
        html = page([dict(items={"coat": {}, "full": {}}, previous="</script><script>")])
        self.assertEqual(html.count("<script>"), 1)
        self.assertNotIn("/*SKIN_DATA*/null", html)
