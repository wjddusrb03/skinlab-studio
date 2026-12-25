"""Regression checks for the optional 3.8 editor without loading model weights."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.data.skin_format import uv_masks, get_body_parts
from src.inference import feature_plan as fp
from src.inference.details import block
from src.inference.reference import prepare


def fixture(arm="classic", band=False):
    _, base = uv_masks(arm)
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[base] = [61, 77, 103, 255]
    if band:
        block(arr, get_body_parts(arm), "hat")[4:6] = [32, 40, 48, 255]
    return Image.fromarray(arr)


def op(key):
    return dict(key=key, area=fp.REGION[key], color=[227, 112, 36], count=3, depth=7, col=3)


class FeaturePlanTests(unittest.TestCase):
    def test_observation_whitelist(self):
        self.assertEqual(
            fp.decode_garment('json {"top":" Shirt ","neck":"SCARF","fastener":2,"extra":"text"}'),
            {"top": "shirt", "neck": "scarf"},
        )
        for raw in ("not JSON", "{}", '{"top":"unused","neck":[]}', "{"):
            self.assertEqual(fp.decode_garment(raw), {})

    def test_no_evidence(self):
        im = Image.new("RGB", (96, 240), "white")
        im.paste("#ecba46", (14, 5, 82, 232))
        im = prepare(im)
        info = dict(framing="portrait", top="white", accessory="unknown", headwear="unknown")
        self.assertEqual(fp.read_garment(None, None, im, info), {})
        self.assertEqual(fp.design(im, info, {"top": "shirt"}), [])
        im.info["segmentation"] = "uncertain"
        self.assertEqual(fp.design(im, {}, {}), [])

    def test_every_edit_is_local(self):
        for arm, k in itertools.product(("classic", "slim"), fp.LABELS):
            with self.subTest(arm=arm, op=k):
                original = fixture(arm, band=True)
                before = np.array(original)
                result, log = fp.apply(original, arm, [op(k)])
                self.assertTrue(np.array_equal(before, np.asarray(original)))
                changed = np.any(before != np.array(result), axis=2)
                self.assertGreater(log["changed"], 0)
                self.assertEqual(changed.sum(), log["changed"])
                self.assertFalse(np.any(changed & ~fp.scope(k, arm)))
                self.assertEqual(log["per_area"]["shoes"], 0)
                for side in ("left", "right"):
                    for part in ("arm", "sleeve"):
                        tile = get_body_parts(arm)[side + "_" + part]
                        for plane, (x, y, u, v) in tile.faces().items():
                            if plane != "top":
                                self.assertFalse(changed[v - 2 : v, x:u].any())
                if k == "hood":
                    self.assertFalse(block(changed, get_body_parts(arm), "hat")[7, :].any())
                    self.assertFalse(block(changed, get_body_parts(arm), "hat")[3:7, 1:7].any())

    def test_guard_against_missing_band(self):
        result, report = fp.apply(fixture(), "classic", [op("band")])
        self.assertEqual(report["changed"], 0)
        self.assertEqual(result.tobytes(), fixture().tobytes())

    def test_locks_and_selection(self):
        ops = list(map(op, ("hood", "shirt", "pleats")))
        for arm in ("classic", "slim"):
            original = fixture(arm)
            full, _ = fp.apply(original, arm, ops)
            for bits in itertools.product((False, True), repeat=4):
                locked = {k for k, bit in zip(fp.AREAS, bits, strict=True) if bit}
                result, report = fp.apply(original, arm, ops, locked=locked)
                for area, mask in fp.regions(arm).items():
                    expected = original if area in locked else full
                    self.assertTrue(
                        np.array_equal(np.asarray(result)[mask], np.asarray(expected)[mask])
                    )
            self.assertEqual(fp.apply(original, arm, ops, enabled=[])[1]["changed"], 0)
            self.assertEqual(
                fp.apply(original, arm, ops, enabled=["shirt"])[0].tobytes(),
                fp.apply(original, arm, [op("shirt")])[0].tobytes(),
            )

    def test_conflicts_and_invalid_inputs(self):
        _, log = fp.apply(fixture(), "classic", [op("shirt"), op("buttons")])
        self.assertEqual(log["operations"][1]["status"], "conflict")
        for kw in (dict(locked=["foot"]), dict(enabled=["typo"])):
            with self.assertRaises(ValueError):
                fp.apply(fixture(), "classic", [], **kw)
        for invalid in (dict(op("hood"), area="legs"), dict(op("hood"), key="missing")):
            with self.assertRaises(ValueError):
                fp.apply(fixture(), "classic", [invalid])

    def test_failed_bounds_check_is_atomic(self):
        def faulty(arr, parts, action):
            arr[63, 63, 0] ^= 1

        original = fixture()
        with patch.object(fp, "paint", faulty), self.assertRaises(ValueError):
            fp.apply(original, "classic", [op("hood")])
        self.assertEqual(original.tobytes(), fixture().tobytes())

    def test_package_roundtrip(self):
        base = fixture()
        result, report = fp.apply(base, "classic", [op("knit")])
        with tempfile.TemporaryDirectory() as root:
            fp.package(root, base, result, report)
            with ZipFile(Path(root) / "edit.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(json.loads(z.read("edit_plan.json")), report)
                self.assertEqual(
                    set(z.namelist()), {"before.png", "skin.png", "mask.png", "edit_plan.json"}
                )
            with Image.open(Path(root) / "mask.png") as mask:
                self.assertEqual(np.count_nonzero(np.asarray(mask)), report["changed"])
            with self.assertRaises(ValueError):
                fp.package(root, base, base, report)
