from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.inference.pilot60 import cuffs, fabric, paint, watch_side
from src.inference.finish import audit
from tests.test_auto60 import outfit


def arms(color):
    return {
        s: {"arm": [{"ink": color} for _ in range(10)], "reliable": True} for s in ("left", "right")
    }


class GarmentStudy(TestCase):
    def test_two_independent_fabric_pairs(self):
        d = dict(
            outfit(),
            top="shirt",
            tie="#22222A",
            outer="#222225",
            skin="#D3926A",
            hair="#AD2448",
            rolled=False,
            arm_length="long",
        )
        samples = arms("#B2C8A3")
        for i in (1, 2):
            samples["right"]["arm"][i]["ink"] = "#33291E"
        marks = {}
        fabric(d, samples, "green dress shirt", marks)
        self.assertEqual(marks, {})
        samples["right"]["arm"][2]["ink"] = "#B2C8A3"
        fabric(d, samples, "green dress shirt", marks)
        self.assertEqual(d["outer"], "#B2C8A3")
        self.assertEqual(d["tie"], "#22222A")

    def test_asymmetric_wrist(self):
        d = dict(
            outfit(), top="shirt", rolled=False, arm_length="long", skin="#CE875C", sleeve="#AF5465"
        )
        lines = {k: dict(forearm=0.83) for k in ("left", "right")}
        samples = arms(d["skin"])
        for v in samples.values():
            v["arm"][4]["ink"] = "#F2E8DF"
        samples["right"]["arm"][9]["ink"] = "#463838"
        marks = {}
        cuffs(d, samples, lines, "rolled sleeves, watch", marks)
        self.assertTrue(d["rolled"])
        self.assertEqual(marks["watch"], "right")
        self.assertIsNone(d["handwear"]["left"]["kind"])

    def test_gold_cluster_requires_dial_and_direction(self):
        pose = dict(
            size=[200, 400],
            joints={
                k: [[0] * 3, [0] * 3, [x, 220, 0.87]] for k, x in (("left", 160), ("right", 40))
            },
        )
        img = Image.new("RGB", (200, 400), "#B68564")
        mask = np.ones((400, 200), bool)
        with patch("src.inference.pilot60.subject", return_value=(img, mask)):
            img.paste("#D9B538", (151, 215, 169, 225))
            self.assertIsNone(watch_side(img, pose))
            img.paste("white", (157, 215, 163, 225))
            self.assertEqual(watch_side(img, pose), "left")
            img.paste(img.crop((150, 210, 170, 230)), (30, 210))
            self.assertIsNone(watch_side(img, pose))

    def test_overlay_and_base_uv(self):
        d = dict(outfit(), top="shirt", wear="specs", beard=False, fringe="classic")
        art = paint(d, {"crop": True})
        self.assertEqual(art.size, (64, 64))
        self.assertTrue(all(audit(art)[k] == 0 for k in ("base_gaps", "unused", "partial_outer")))
        self.assertNotEqual(paint(d, {}).tobytes(), art.tobytes())
