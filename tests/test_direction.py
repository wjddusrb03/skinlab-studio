"""Check that external review plans cannot overwrite locked UVs or the source."""

import unittest

import numpy as np
from PIL import Image

from src.data.skin_format import uv_masks, get_body_parts
from src.inference.direction import direct
from src.inference.details import block
from src.inference.feature_plan import digest


def base(arm="classic"):
    _, mask = uv_masks(arm)
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[mask] = [20, 50, 72, 255]
    block(arr, get_body_parts(arm), "hat")[0, 0] = [40, 40, 40, 255]
    plan = dict(
        schema="skinlab.uv/1",
        arm=arm,
        areas=["head"],
        source_sha256=digest(arr),
        palette={"a": "#abcdef"},
        strokes=[dict(part="hat", face="front", rows=["-a."])],
    )
    return Image.fromarray(arr), plan


class DirectionTests(unittest.TestCase):
    def test_immutable_replay(self):
        for arm in ("classic", "slim"):
            before, plan = base(arm)
            after, log = direct(before, plan)
            self.assertEqual(digest(np.asarray(before)), plan["source_sha256"])
            self.assertEqual(log["changed"], dict(head=2, coat=0, legs=0, shoes=0))
            self.assertTrue(np.array_equal(np.asarray(direct(before, log)[0]), np.asarray(after)))
            row = block(np.asarray(after), get_body_parts(arm), "hat")[0]
            self.assertEqual(tuple(row[0]), (0, 0, 0, 0))
            self.assertEqual(tuple(row[1]), (171, 205, 239, 255))
            with self.assertRaises(ValueError):
                direct(after, plan)

    def test_invalid_strokes(self):
        before, plan = base()
        for change in (
            dict(part="head"),
            dict(part="jacket"),
            dict(face="wrong"),
            dict(part=[]),
            dict(face={}),
            dict(rows=["a?"]),
            dict(rows=["."]),
            dict(rows=["a" * 9]),
            dict(rows=[]),
            dict(y=-1),
            dict(x=7),
            dict(y=8),
            dict(rows=["a", None]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                direct(before, dict(plan, strokes=[dict(plan["strokes"][0], **change)]))
        self.assertEqual(digest(np.asarray(before)), plan["source_sha256"])

    def test_shoes_locked(self):
        before, plan = base()
        plan.update(
            areas=["legs"], strokes=[dict(part="right_pants", face="front", rows=["a"], y=8)]
        )
        self.assertEqual(direct(before, plan)[1]["changed"]["legs"], 1)
        plan["strokes"][0]["y"] = 9
        with self.assertRaises(ValueError):
            direct(before, plan)

    def test_slim_width(self):
        for arm in ("classic", "slim"):
            before, plan = base(arm)
            plan.update(
                areas=["coat"], strokes=[dict(part="left_arm", face="front", rows=["aaaa"])]
            )
            if arm == "classic":
                self.assertEqual(direct(before, plan)[1]["changed"]["coat"], 4)
            else:
                with self.assertRaises(ValueError):
                    direct(before, plan)
