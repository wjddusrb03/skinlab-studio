"""Invariants for held-out visual measurements. No model or network access."""

import unittest

from scripts.score_holdout42 import classify, family, reference, summarize, wilson


class TestHeldOut(unittest.TestCase):
    def sample(self, code="111", rank=11):
        version = {
            "hair": "#FEC200",
            "top": "#202120",
            "glasses": False,
            "tie": False,
            "short": True,
            "skirt": False,
        }
        return dict(
            code=code,
            rank=rank,
            sha256=code,
            labels=["yellow blue/black n y n y x"] * 3,
            framing="full",
            info=dict(
                framing="upper", hair="brown or blond", top="blue", headwear="", accessory=""
            ),
            v41=version,
            v42=dict(version, top="#FFFFFF"),
        )

    def test_multiple_colors_and_unknown(self):
        votes = ["yellow blue/black n y y x y", "yellow blue n x n y x", "gray red y n x n y"]
        ref = reference(votes)
        self.assertEqual(ref["hair"], ["yellow"])
        self.assertEqual(ref["top"], ["blue"])
        self.assertIs(ref["glasses"], False)
        self.assertIsNone(ref["tie"])
        self.assertIsNone(ref["short"])
        self.assertIsNone(ref["full"])
        self.assertIs(ref["skirt"], True)

    def test_color_and_text_are_separate(self):
        row = classify(self.sample())
        self.assertTrue(row["caption"]["matches"]["both"])
        self.assertFalse(row["caption"]["matches"]["both_first"])
        self.assertTrue(row["v41"]["matches"]["both"])
        self.assertFalse(row["v42"]["matches"]["both"])
        self.assertFalse(row["v41"]["matches"]["full"])
        self.assertTrue(row["v42"]["matches"]["full"])
        self.assertIsNone(row["v42"]["matches"]["skirt"])

    def test_missing_is_not_a_success(self):
        obj = self.sample()
        for k in ("info", "v42", "framing"):
            del obj[k]
        row = classify(obj)
        self.assertFalse(row["caption"]["matches"]["glasses"])
        self.assertFalse(row["v42"]["matches"]["both"])
        self.assertFalse(row["v42"]["matches"]["tie"])

    def test_exclusion_for_absent_hair(self):
        obj = self.sample()
        obj["labels"] = ["x yellow n n n n x"] * 3
        row = classify(obj)
        self.assertIsNone(row["caption"]["matches"]["both"])
        self.assertIsNone(row["v42"]["matches"]["both"])
        self.assertFalse(row["v42"]["matches"]["top"])

    def test_groups_and_duplicate_hash(self):
        rows = [self.sample(str(i), 11 + i // 5 if i < 50 else 0) for i in range(56)]
        report, _ = summarize(rows)
        self.assertEqual(report["holdout"]["v42"]["short_present"], [50, 50])
        self.assertEqual(report["development"]["caption"]["both"], [6, 6])
        self.assertEqual(report["holdout"]["v42"]["skirt"], [0, 0])
        self.assertEqual(report["shifts"]["full"]["gained"], 50)
        self.assertEqual(report["shifts"]["both"]["lost"], 50)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        rows[-1]["sha256"] = rows[0]["sha256"]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_conversions(self):
        for code, word in [
            ("#232323", "black"),
            ("#abcfe5", "blue"),
            ("#ff2540", "red"),
            ("#a79c9c", "gray"),
        ]:
            self.assertEqual(family(code), word)
        self.assertIsNone(wilson(0, 0))
        self.assertLess(wilson(10, 10)[0], 100)
