import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.data.skin_format import uv_masks
from src.inference.retouch import changes, combine, region_mask
from src.inference.review import decision, inspect_pixels, face_imbalance, Reviewer
from src.inference.studio import review_batch


def plain(color, arm="classic"):
    im = np.zeros((64, 64, 4), dtype=np.uint8)
    im[uv_masks(arm)[1]] = (*color, 255)
    return Image.fromarray(im)


def row(score, flat=False, change=10, imbalance=8):
    return dict(
        score=score,
        changed=change,
        imbalance=imbalance,
        edges={"face": 0 if flat else 0.25, "coat": 0.5, "legs": 0.1},
    )


class ReviewTests(unittest.TestCase):
    def test_masks_cover_valid_texels(self):
        for arm in ("classic", "slim"):
            masks = [region_mask(k, arm) for k in ("head", "coat", "legs")]
            np.testing.assert_array_equal(np.sum(masks, axis=0), uv_masks(arm)[0])
            face = region_mask("face", arm)
            self.assertEqual(face.sum(), 128)
            self.assertTrue(face[8:16, 8:16].all() and face[8:16, 40:48].all())
            self.assertFalse(np.any(face & ~masks[0]))
        with self.assertRaises(ValueError):
            region_mask("arms")

    def test_exact_rgba_lock(self):
        for arm in ("classic", "slim"):
            for region in ("face", "head", "coat", "legs"):
                before = plain((1, 2, 3), arm)
                before.putpixel((0, 0), (10, 7, 6, 0))
                proposal = plain((40, 50, 60), arm)
                proposal.putpixel((41, 9), (7, 8, 9, 113))
                out = combine(before, proposal, region, arm)
                mask = region_mask(region, arm)
                self.assertGreater(changes(before, out, region, arm), 0)
                np.testing.assert_array_equal(np.asarray(out)[~mask], np.asarray(before)[~mask])
                np.testing.assert_array_equal(np.asarray(out)[mask], np.asarray(proposal)[mask])
                with self.assertRaises(ValueError):
                    changes(before, proposal, region, arm)
        with self.assertRaises(ValueError):
            combine(plain((1, 2, 3)), Image.new("RGBA", (64, 64)), "face")

    def test_detail_checks(self):
        im = plain((5, 5, 5))
        self.assertEqual(inspect_pixels(im, "classic")["face"], 0)
        im.putpixel((10, 12), (255, 255, 255, 255))
        self.assertGreater(face_imbalance(im, "classic"), 0)
        im.putpixel((13, 12), (255, 255, 255, 255))
        self.assertEqual(face_imbalance(im, "classic"), 0)
        self.assertGreater(inspect_pixels(im, "classic")["face"], 0.04)

    def test_keep_original(self):
        for rows in (
            [row(0.3), row(0.302)],
            [row(0.3), row(0.33, flat=True)],
            [row(0.3), row(0.4, change=0)],
            [row(0.3, flat=True), row(0.28)],
        ):
            self.assertEqual(decision(rows, "face")[0], 0)
        self.assertEqual(decision([row(0.3, flat=True), row(0.299)], "face")[0], 1)
        self.assertEqual(decision([row(0.3), row(0.32, flat=True)], "coat")[0], 1)

    def test_balance_and_simple_switches(self):
        rows = [row(0.3), row(0.33, imbalance=60), row(0.326, imbalance=5)]
        self.assertEqual(decision(rows, "face")[0], 2)
        self.assertEqual(decision(rows, "face", prefer_balance=False)[0], 1)
        self.assertEqual(decision(rows, "coat")[0], 1)
        rows = [row(0.3, True), row(0.29)]
        self.assertEqual(decision(rows), [1, 0])
        self.assertEqual(decision(rows, protect_simple=False), [0, 1])

    def test_reference_weight(self):
        reviewer = Reviewer.__new__(Reviewer)
        reviewer.encode = Mock(
            return_value=(np.array([[1, 0], [0, 1], [0, 1]]), np.array([[1, 0]]))
        )
        result = reviewer.score([(None, None)], "green", reference=object())[0]
        self.assertAlmostEqual(result["reference"], 1 / 3)
        self.assertAlmostEqual(result["score"], 0.65 * 2 / 3 + 0.35 / 3)

    def test_reject_outside_edit_before_render(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("src.inference.studio.blender_job") as job,
        ):
            with self.assertRaises(ValueError):
                review_batch(
                    None,
                    Path(folder),
                    [plain((0, 0, 0)), plain((255, 255, 255))],
                    "classic",
                    "robot",
                    region="face",
                )
            job.assert_not_called()


if __name__ == "__main__":
    unittest.main()
