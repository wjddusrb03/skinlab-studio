import unittest
from scripts.score_holdout50 import RANKS, summarize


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
                    v49=d,
                    v50=d.copy(),
                    info=dict(
                        hair="black", top="black", framing="full", accessory="none", headwear="none"
                    ),
                    framing="full",
                    votes=dict(v49=["yy"] * 3, v50=["yy"] * 3),
                )
            )
    return result


class TestCurrent(unittest.TestCase):
    def test_paired_order_and_two_metrics(self):
        rows = sample()
        rows[0]["v49"]["hair"] = "#EEEEEE"
        rows[0]["votes"]["v49"] = ["ny"] * 3
        rows[5]["labels"] = ["black black n y y n n"] * 3
        rows[5]["v50"]["tie"] = True
        score, grades = summarize(rows)
        self.assertTrue(score["decision"]["accept"])
        self.assertEqual(score["paired"]["all"]["v50"], [50, 50])
        self.assertEqual(score["paired"]["all"]["v49"], [48, 50])
        self.assertFalse(grades[0]["v49"]["hair"])
        self.assertEqual(score["paired"]["family_hair"]["gained"], [rows[0]["code"]])
        rows[10]["v50"]["top"] = "#FFFFFF"
        score, _ = summarize(rows)
        self.assertEqual(score["paired"]["family_top"]["lost"], [rows[10]["code"]])
        self.assertEqual(score["paired"]["top"]["lost"], [])

    def test_cannot_recount_and_missing_candidate(self):
        rows = sample()
        del rows[8]["v50"]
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

    def test_false_positive_reductions_alone_are_insufficient(self):
        rows = sample()
        for idx in (0, 5, 10):
            rows[idx]["v49"]["short"] = True
        score, _ = summarize(rows)
        self.assertTrue(score["decision"]["previous_rule"])
        self.assertFalse(score["decision"]["accept"])
        rows[20]["labels"] = ["black black n y n n y"] * 3
        rows[20]["v50"]["skirt"] = True
        rows[10]["v49"]["hair"] = "#efefef"
        rows[10]["votes"]["v49"] = ["ny"] * 3
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        rows[25]["labels"] = ["black black n y y n n"] * 3
        rows[25]["v49"]["tie"] = True
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_protect_glasses(self):
        rows = sample()
        for n in (0, 5, 10):
            rows[n]["labels"] = ["black black n y n y n"] * 3
            rows[n]["v50"]["short"] = True
        rows[20]["labels"] = ["black black y y n n n"] * 3
        rows[20]["v49"]["glasses"] = True
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_one_title_is_insufficient(self):
        rows = sample()
        for r in rows[:4]:
            r["v49"]["hair"] = "#FFFFFF"
            r["votes"]["v49"] = ["ny"] * 3
        score, _ = summarize(rows)
        self.assertEqual(score["decision"]["hair_gain"], 4)
        self.assertFalse(score["decision"]["accept"])

    def test_tied_color_inconsistent_votes_removed(self):
        rows = sample()
        rows[0]["votes"]["v49"] = ["ny"] * 3
        score, g = summarize(rows)
        self.assertIsNone(g[0]["v49"]["hair"])
        self.assertIsNone(g[0]["v50"]["hair"])
        self.assertEqual(score["paired"]["all"]["v50"], [49, 49])
