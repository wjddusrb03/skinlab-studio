import unittest
from scripts.score_holdout44 import RANKS, summarize


def sample():
    result = []
    for n in RANKS:
        for j in range(5):
            k = f"{n:02d}{j}"
            d = dict(
                hair="#333333", top="#222222", tie=False, short=False, skirt=False, glasses=False
            )
            result.append(
                dict(
                    code=k,
                    sha256=k,
                    pixels=k,
                    rank=n,
                    labels=["black black n y n n n"] * 3,
                    v43=d,
                    v44=d.copy(),
                    info=dict(
                        hair="black", top="black", framing="full", accessory="none", headwear="none"
                    ),
                    framing="full",
                    votes=dict(v43=["yy"] * 3, v44=["yy"] * 3),
                )
            )
    return result


class TestCurrent(unittest.TestCase):
    def test_paired_order_and_two_metrics(self):
        rows = sample()
        rows[0]["v43"]["top"] = "#EEEEEE"
        rows[0]["votes"]["v43"] = ["yn"] * 3
        rows[5]["v43"]["tie"] = True
        score, grades = summarize(rows)
        self.assertTrue(score["decision"]["accept"])
        self.assertEqual(score["paired"]["all"]["v44"], [50, 50])
        self.assertEqual(score["paired"]["all"]["v43"], [48, 50])
        self.assertFalse(grades[0]["v43"]["top"])
        self.assertEqual(score["paired"]["family_top"]["gained"], [rows[0]["code"]])
        rows[10]["v44"]["top"] = "#FFFFFF"
        score, _ = summarize(rows)
        self.assertEqual(score["paired"]["family_top"]["lost"], [rows[10]["code"]])
        self.assertEqual(score["paired"]["top"]["lost"], [])

    def test_cannot_recount_and_missing_candidate(self):
        rows = sample()
        del rows[8]["v44"]
        s, _ = summarize(rows)
        self.assertFalse(s["decision"]["accept"])
        self.assertEqual(s["candidate_errors"], [rows[8]["code"]])
        rows[-1]["pixels"] = rows[0]["pixels"]
        with self.assertRaises(ValueError):
            summarize(rows)
        rows = sample()
        rows[3]["rank"] = 7
        with self.assertRaises(ValueError):
            summarize(rows)
