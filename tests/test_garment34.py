"""Verify stripe measurements and the UV islands of the 3.4 garment candidates."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts, uv_masks
from src.inference.details import block
from src.inference.garment34 import garment_masks, garment_options, measure, spans
from src.inference.retouch import region_mask


class TestGarments(unittest.TestCase):
    def setUp(self):
        self.info = dict(top="green cardigan", inner="white shirt", hair="braided", framing="full")
        self.colors = dict(
            face="#D19261",
            hair="#E2E4E4",
            top="#127456",
            sleeve="#127456",
            inner="#EDD8AB",
            bottom="#472411",
        )
        self.drawing = Image.new("RGB", (120, 250), "white")

    def test_ignore_short_runs(self):
        a = np.array([0, 1, 1, 1, 0, 1, 0, 1, 1], dtype=bool)
        self.assertEqual(spans(a, 2), [(1, 4), (7, 9)])

    def test_stripe_inside_garment(self):
        a = np.zeros((240, 120, 3), np.uint8)
        a[48:120] = (220, 164, 70)
        a[66:78] = (21, 99, 43)
        photo = Image.fromarray(a)
        with (
            patch(
                "src.inference.garment34.subject", return_value=(photo, np.ones((240, 120), bool))
            ),
            patch("src.inference.garment34.layout", return_value=({}, (0.17, 0.33))),
        ):
            m, _ = measure(
                photo,
                self.info,
                dict(top=(220, 164, 70), inner=(220, 164, 70), stripe=(21, 99, 43)),
            )
        self.assertEqual((m["top"], m["hem"]), (48, 120))
        self.assertEqual(m["stripe"], [3, 2])

    def test_unsupported(self):
        for change in (dict(framing="portrait"), dict(top="unknown"), dict(top="plain shirt")):
            options, meta, crop = garment_options(
                None, "classic", dict(self.info, **change), self.colors, None
            )
            self.assertFalse(options)
            self.assertFalse(meta)
            self.assertIsNone(crop)

    def test_no_leakage(self):
        data = dict(top=50, hem=117, inner_end=6, opening=4, stripe=None, scarf_end=6)
        for arm in ("slim", "classic"):
            a = np.zeros((64, 64, 4), dtype=np.uint8)
            a[uv_masks(arm)[1]] = (120, 93, 84, 255)
            p = get_body_parts(arm)
            block(a, p, "jacket")[:7, 0] = [163, 164, 164, 255]
            t, s = garment_masks(arm)
            self.assertFalse((t & s).any())
            self.assertFalse(((t | s) & ~region_mask("coat", arm)).any())
            for hand in ("left", "right"):
                for name in ("arm", "sleeve"):
                    key = hand + "_" + name
                    for side in ("front", "right", "back", "left"):
                        self.assertFalse(block(s, p, key, side)[10:].any())
                    self.assertFalse(block(s, p, key, "bottom").any())
            with patch("src.inference.garment34.measure", return_value=(data, self.drawing)):
                variants, _, _ = garment_options(
                    Image.fromarray(a), arm, self.info, self.colors, self.drawing
                )
            both, torso, sleeves = map(np.asarray, variants)
            self.assertTrue(
                np.array_equal(block(both, p, "jacket")[:7, 0], block(a, p, "jacket")[:7, 0])
            )
            for img, area in ((both, t | s), (torso, t), (sleeves, s)):
                self.assertTrue(np.array_equal(img[~area], a[~area]))
                self.assertTrue(np.array_equal(img[area], both[area]))
                self.assertFalse(np.array_equal(img[area], a[area]))
