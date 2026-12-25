from unittest import TestCase
from unittest.mock import patch
import numpy as np
from src.inference.pilot59 import (
    continuous_sleeves,
    boots,
    pale_hands,
    pair_color,
    neck_color,
    missed_fold,
    refine,
    paint,
)
from tests.test_auto59 import outfit
from tests.test_auto51 import audit
from src.inference.finish import audit as inspect_pixels
from src.inference.atelier59 import build


def samples():
    hands = {
        k: dict(
            reliable=True,
            knuckles=True,
            arm=[dict(ink="#DFE8FC") for _ in range(10)],
            palm=dict(skin=0.75, light=0.05, ink="#E9BEA1"),
        )
        for k in ("left", "right")
    }
    lines = {k: dict(hand=True, forearm=0.2, fabric=0.74, end_cloth=0.6) for k in hands}
    return hands, lines


class TestPilot(TestCase):
    def test_requires_two_gloves(self):
        arms, lines = samples()
        for a in arms.values():
            a["palm"].update(skin=0.01, light=0.49, ink="#B4B6C2")
        self.assertTrue(pale_hands(arms, lines))
        arms["left"]["palm"]["light"] = 0.99
        self.assertFalse(pale_hands(arms, lines))
        self.assertFalse(pale_hands({}, lines))

    def test_full_sleeve_evidence(self):
        arms, lines = samples()
        d = dict(outfit(), sleeve="#DFE8FC", skin="#E5BF9D")
        self.assertTrue(continuous_sleeves(arms, lines, d))
        arms["right"]["arm"][7]["ink"] = "#E5BF9D"
        self.assertFalse(continuous_sleeves(arms, lines, d))
        self.assertFalse(continuous_sleeves(arms, {}, d))

    def test_matching_shoes(self):
        pix = np.full((320, 120, 3), [42, 120, 110], float)
        mask = np.ones((320, 120), bool)
        d = dict(skin="#EDBB96")
        self.assertEqual(boots(pix, mask, d), "#2A786E")
        mask[:, :60] = False
        self.assertIsNone(boots(pix, mask, d))
        self.assertIsNone(pair_color(["#DDFFDD", None]))
        self.assertIsNone(pair_color(["#DDFFDD", "#883355"]))

    def test_neck_vote(self):
        pix = np.full((95, 100, 3), [251, 244, 238], float)
        mask = np.ones((95, 100), bool)
        d = dict(skin="#E5BE97", outer="#FFF9FE", hair="#422F46")
        with patch("src.inference.pilot59.window", return_value=(pix, mask)):
            self.assertIsNone(neck_color(None, None, d))
            pix[46:83, 40:60] = [46, 134, 128]
            self.assertEqual(neck_color(None, None, d), "#2E8680")
            mask[:] = False
            self.assertIsNone(neck_color(None, None, d))

    def test_folded_under_low_resolution(self):
        arms, _ = samples()
        d = dict(outfit(), sleeve="#92A5CA", arm_length="long", rolled=False)
        for m in arms.values():
            for n in (6, 7):
                m["arm"][n]["ink"] = "#D38F66"
        marks = {}
        missed_fold(d, arms, "long sleeves", None, None, None, marks)
        self.assertFalse(marks)
        missed_fold(d, arms, "white cuffs", None, None, None, marks)
        self.assertTrue(d["rolled"])
        self.assertEqual(d["skin"], "#D38F66")
        self.assertEqual(marks["lining"], "#DFE8FC")

    def test_frame_and_hair_uv(self):
        d = dict(outfit(), fringe="classic", wear="specs", beard=False)
        for kind in ("crop", "shoulders", "long"):
            skin = paint(d, {"locks": kind})
            self.assertEqual(skin.size, (64, 64))
            self.assertFalse(inspect_pixels(skin)["base_gaps"])
        self.assertEqual(paint(d, {}).tobytes(), build(d).tobytes())

    def test_no_pose_no_revision(self):
        d = outfit()
        self.assertEqual(refine(None, d, audit(), None, {}), (d, {}))
