"""Check curation, model isolation, and the unchanged default without user weights."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from importlib.util import find_spec

import numpy as np
from PIL import Image

from scripts.catalog_skins import catalog
from scripts.curate_parts import family, annotate
from src.data.front import composite, FRONT
from src.data.skin_format import uv_masks, get_body_parts
from src.data.skin_render import render_view
from src.inference.front_detail import apply_prediction, REGIONS, refine
from src.inference.reference_flow import add_detail_candidates


def atlas(arm="classic", overlay=False):
    valid, base = uv_masks(arm)
    a = np.random.default_rng(26).integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    a[base, 3] = 255
    a[~(valid if overlay else base), 3] = 0
    return Image.fromarray(a)


class FrontDataTests(unittest.TestCase):
    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "raw").mkdir()
            skin = atlas()
            skin.save(folder / "raw" / "a.png")
            a = np.array(skin)
            a[0, 0] = 255
            Image.fromarray(a).save(folder / "raw" / "b.png")
            a[8, 8, 3] = 100
            Image.fromarray(a).save(folder / "raw" / "c.png")
            row = dict(model_type="classic", source="local-test", license="mit")
            rows = [dict(row, relpath=x + ".png") for x in ("a", "b", "c", "../a")]
            rows.append(dict(row, relpath="a.png", license="unknown"))
            path = folder / "metadata.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            stats = catalog(path, folder / "cache")
            self.assertEqual(stats["cached"], 1)
            self.assertEqual(stats["counts"]["duplicate"], 1)
            self.assertEqual(stats["counts"]["base_nonopaque"], 1)
            self.assertEqual(stats["counts"]["missing"], 1)
            self.assertEqual((folder / "cache" / "atlases.rgba").stat().st_size, 64 * 64 * 4)

    def test_front_projection(self):
        skin = atlas(overlay=True)
        front = composite(np.array(skin)[None])[0]
        expected = np.array(render_view(skin, scale=1))[:, :, :3]
        np.testing.assert_array_equal(front, expected)
        self.assertEqual(family(front), family(front[:, ::-1]))
        tags, words, caption = annotate(front, "long hair, glasses and boots, copy NOISE")
        self.assertEqual(len(tags), 6)
        self.assertEqual(words, ["boots", "glasses", "long hair"])
        self.assertNotIn("NOISE", caption)


class RefinementTests(unittest.TestCase):
    def test_protection(self):
        for model in ("classic", "slim"):
            with self.subTest(model=model):
                # Make each possible surface visibility explicit, including hidden RGB.
                parts = get_body_parts(model)
                a = np.array(atlas(model))
                can_change = np.zeros((64, 64), bool)
                for base, over, _, y in FRONT:
                    left, t, r, b = parts[over].front
                    x, z, u, v = parts[base].front
                    a[t:b, left, 3] = 128
                    a[t:b, left + 1, 3] = 255
                    can_change[t:b, left + 1] = True
                    can_change[z:v, x + 2 : u] = True
                    if y == 0:
                        can_change[t + 3 : t + 7, left:r] = False
                        can_change[z + 3 : z + 7, x:u] = False
                img = Image.fromarray(a)
                proposal = np.zeros((32, 16, 3))
                new = apply_prediction(img, model, proposal, REGIONS, 1, True)
                out = np.array(new)
                np.testing.assert_array_equal(a[..., 3], out[..., 3])
                np.testing.assert_array_equal(a[~can_change], out[~can_change])
                self.assertTrue((out[can_change, :3] == 0).all())
                self.assertEqual(img.tobytes(), a.tobytes())

    def test_limb_selection_and_slim_remap(self):
        guide = np.broadcast_to(np.arange(16)[None, :, None] * 10, (32, 16, 3))
        for arm, columns in (("classic", [0, 10, 20, 30]), ("slim", [0, 20, 30])):
            skin = atlas(arm)
            with patch("src.inference.front_detail.predict", return_value=guide):
                out = refine(skin, arm, regions=["coat"], strength=1)
            x, y, r, _ = get_body_parts(arm)["right_arm"].front
            self.assertEqual(np.array(out)[y, x:r, 0].tolist(), columns)
            self.assertEqual(
                np.any(np.array(out) != np.array(skin), axis=2).sum(), 12 * (8 + 2 * len(columns))
            )

    def test_reject_invalid_or_no_change(self):
        skin = atlas()
        pred = np.zeros((32, 16, 3))
        self.assertEqual(
            skin.tobytes(), apply_prediction(skin, "classic", pred, REGIONS, 0, False).tobytes()
        )
        for regions, strength in (([], 1), (["tail"], 1), (REGIONS, 1.1), (REGIONS, -1)):
            with self.assertRaises(ValueError):
                apply_prediction(skin, "classic", pred, regions, strength, True)
        with self.assertRaises(ValueError):
            apply_prediction(skin, "classic", pred + np.nan, REGIONS, 1, False)

    def test_candidates(self):
        skins = [atlas() for _ in range(5)]
        labels = ["sdxl-" + str(i) for i in range(4)] + ["preset-legs"]
        with (
            patch("src.inference.reference_flow.available", return_value=["regression", "flow"]),
            patch(
                "src.inference.reference_flow.refine",
                side_effect=[Image.new("RGBA", (64, 64), (i, 2, 3, 255)) for i in range(4)],
            ) as run,
        ):
            add_detail_candidates(skins, labels, "off", 26)
            run.assert_not_called()
            add_detail_candidates(skins, labels, "both", 26)
            self.assertEqual(len(skins), 9)
            self.assertEqual(labels[-1], "flow-preset-legs")
            self.assertEqual(labels[5], "regression-sdxl-0")
            with self.assertRaises(ValueError):
                add_detail_candidates(skins, labels, "../x", 26)
        with (
            patch("src.inference.reference_flow.available", return_value=["flow"]),
            patch("src.inference.reference_flow.refine", return_value=skins[0]),
        ):
            keep = skins[:1]
            add_detail_candidates(keep, labels[:1], "flow", 26)
            self.assertEqual(len(keep), 1)


@unittest.skipUnless(find_spec("torch"), "optional torch dependency")
class GenerationTests(unittest.TestCase):
    def test_seed_and_mask(self):
        import torch
        from src.models.front_detail import FrontDetail, coarsen, generate

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(26)
            net = FrontDetail().eval()
            self.assertEqual(net.mask.sum().item(), 352)
            guide = coarsen(torch.rand(1, 3, 32, 16) * net.mask)
            state = torch.random.get_rng_state()
            first = generate(net, guide, "flow", 42, steps=2)
            self.assertTrue(torch.equal(first, generate(net, guide, "flow", 42, steps=2)))
            self.assertFalse(torch.equal(first, generate(net, guide, "flow", 43, steps=2)))
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            self.assertLessEqual(first.abs().max().item(), 1)
            self.assertTrue((first * (1 - net.mask) == 0).all())
            self.assertTrue(
                torch.equal(
                    generate(net, guide, "regression", 1), generate(net, guide, "regression", 42)
                )
            )
