"""Guards for layer filtering, appearance presets and reference transfer."""

import unittest

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts, uv_masks
from src.inference.details import detail_skin
from src.inference.finish import filter_shells
from src.inference.retouch import region_mask
from src.inference.review import suggest_region


def plain(arm="classic", color=(34, 98, 199, 255)):
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[uv_masks(arm)[1]] = color
    return Image.fromarray(a)


class DetailTests(unittest.TestCase):
    def test_auto_groups(self):
        for arm in ("classic", "slim"):
            original = plain(arm)
            a = np.array(original)
            valid, base = uv_masks(arm)
            group = region_mask("coat", arm) & ~base
            a[group] = [220, 130, 120, 255]
            a[9, 42] = [20, 20, 20, 170]
            image = Image.fromarray(a)
            keep = np.asarray(filter_shells(image, arm, "preserve"))
            np.testing.assert_array_equal(keep, a)
            out = np.asarray(filter_shells(image, arm, "auto"))
            self.assertTrue(np.all(out[group] == 0))
            np.testing.assert_array_equal(out[~group], a[~group])
            self.assertEqual(filter_shells(image, arm, "base").tobytes(), original.tobytes())
            self.assertFalse(out[~valid].any())
        with self.assertRaises(ValueError):
            filter_shells(original, policy="other")

    def test_human_face_lock(self):
        for arm in ("classic", "slim"):
            original = plain(arm)
            for style in ("fringe", "parted"):
                im, n = detail_skin(original, arm, style, tone="#DEAC9B", eyes="#51983F")
                mask = region_mask("face", arm)
                np.testing.assert_array_equal(np.asarray(im)[~mask], np.asarray(original)[~mask])
                self.assertTrue(0 < n <= 128)
                self.assertEqual(im.getpixel((10, 13)), (81, 152, 63, 255))
                self.assertEqual(im.getpixel((13, 13)), im.getpixel((10, 13)))
                self.assertEqual(im.getpixel((11, 14)), (222, 172, 155, 255))
                self.assertEqual(im.getpixel((40, 8))[3], 255)
                self.assertEqual(im.getpixel((42, 13))[3], 0)

    def test_trim_only_touches_empty_shell(self):
        for arm in ("classic", "slim"):
            src = plain(arm)
            src.putpixel((20, 36), (5, 1, 2, 99))
            out, n = detail_skin(src, arm, raised=True)
            allowed = region_mask("coat", arm) & ~uv_masks(arm)[1] & (np.asarray(src)[:, :, 3] == 0)
            np.testing.assert_array_equal(np.asarray(src)[~allowed], np.asarray(out)[~allowed])
            self.assertGreater(n, 0)
            self.assertEqual(detail_skin(out, arm, raised=True)[1], 0)

    def test_donor_exact_and_conflict(self):
        original = plain()
        donor = plain(color=(5, 77, 122, 255))
        donor.putpixel((21, 38), (8, 7, 6, 101))
        result, n = detail_skin(original, "classic", donor=donor, regions=["coat"])
        mask = region_mask("coat")
        np.testing.assert_array_equal(np.asarray(result)[mask], np.asarray(donor)[mask])
        np.testing.assert_array_equal(np.asarray(result)[~mask], np.asarray(original)[~mask])
        self.assertGreater(n, 0)
        with self.assertRaises(ValueError):
            detail_skin(original, "classic", style="fringe", donor=donor, regions=["head"])
        with self.assertRaises(ValueError):
            detail_skin(original, "classic", regions=["head"])

    def test_suggest_avoids_mask(self):
        im = plain()
        self.assertEqual(suggest_region(im, "classic", "blue hair"), "face")
        self.assertEqual(suggest_region(im, "classic", "silver helmet"), "coat")
        for k in ("body", "right_leg", "left_leg"):
            x, y, u, v = get_body_parts()[k].front
            for i in range(y, v, 2):
                im.paste((255, 255, 255, 255), (x, i, u, i + 1))
        self.assertIsNone(suggest_region(im, "classic", "masked ninja"))
