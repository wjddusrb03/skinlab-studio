import unittest
from scripts.score_holdout63 import RANKS, summarize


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
                    v50=d,
                    v62=d.copy(),
                    accessory_votes=["nnnn"] * 3,
                    bow_votes=["y"] * 3 if j == 4 else ["n"] * 3,
                    bow50=None,
                    bow62=None,
                    bow="#AA3333" if j == 4 else None,
                    v63=d.copy(),
                    info=dict(
                        hair="black", top="black", framing="full", accessory="none", headwear="none"
                    ),
                    framing="full",
                    votes=dict(v50=["yy"] * 3, v63=["yy"] * 3),
                )
            )
    for r in result[-5:]:
        r["labels"] = ["black black n y n y n"] * 3
        r["v50"]["short"] = r["v63"]["short"] = True
    for r in result[-2:]:
        r.update(accessory_votes=["nnyy"] * 3, local63=dict(ends=dict(glove="wrist", bare=True)))
    return result


class TestCurrent(unittest.TestCase):
    def test_separate_middle_swatches(self):
        rows = sample()
        rows[1]["v62"]["hair"] = "#AB4924"
        rows[1]["votes"]["v62"] = ["ny"] * 3
        score = summarize(rows)[0]
        self.assertEqual(score["interim"]["hair"]["v62"], [49, 50])
        self.assertEqual(score["paired"]["hair"]["v63"], [50, 50])

    def test_detail_gate(self):
        for key in ("glove", "bare", "rolled"):
            rows = sample()
            for idx in (0, 5, 10):
                rows[idx]["labels"] = ["black black n y n y n"] * 3
                rows[idx]["v63"]["short"] = True
            self.assertTrue(summarize(rows)[0]["decision"]["accept"])
            rows[0]["local63"] = {"ends": {key: True}}
            self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_ceiling_and_bow_gate(self):
        rows = sample()
        for j in (0, 5, 10):
            rows[j]["labels"] = ["black black n y n y n"] * 3
            rows[j]["v63"]["short"] = True
        for r in rows[-2:]:
            r["local62"] = r["local63"].copy()
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])
        rows[12]["local62"] = {"ends": {"glove": "wrist"}}
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        for r in rows:
            r["bow62"] = r["bow"]
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        rows[4]["bow"] = None
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_detail_votes(self):
        rows = sample()
        rows[1]["v62"]["hair"] = rows[1]["v63"]["hair"] = "#CCCCDD"
        rows[1]["votes"]["v63"] = ["ny"] * 3
        self.assertEqual(summarize(rows)[0]["interim"]["hair"]["v62"], [49, 50])
        rows[0].update(
            accessory_votes=["nyyx", "nyyn", "nyxy"], local63=dict(ends=dict(rolled=True))
        )
        summary, _ = summarize(rows)
        a = summary["accessories"]
        self.assertEqual(a["bare"]["skip"], [rows[0]["code"]])
        self.assertEqual(a["glove"]["miss"], [rows[0]["code"]])
        self.assertEqual(a["rolled"]["hit"], [rows[0]["code"]])
        rows[0]["accessory_votes"].pop()
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_paired_order_and_two_metrics(self):
        rows = sample()
        rows[0]["v50"]["hair"] = rows[0]["v62"]["hair"] = "#EEEEEE"
        rows[0]["votes"]["v50"] = ["ny"] * 3
        rows[5]["labels"] = ["black black n y n y n"] * 3
        rows[5]["v63"]["short"] = True
        score, grades = summarize(rows)
        self.assertTrue(score["decision"]["accept"])
        self.assertEqual(score["paired"]["all"]["v63"], [50, 50])
        self.assertEqual(score["paired"]["all"]["v50"], [48, 50])
        self.assertFalse(grades[0]["v50"]["hair"])
        self.assertEqual(score["paired"]["family_hair"]["gained"], [rows[0]["code"]])
        rows[10]["v63"]["top"] = "#FFFFFF"
        score, _ = summarize(rows)
        self.assertEqual(score["paired"]["family_top"]["lost"], [rows[10]["code"]])
        self.assertEqual(score["paired"]["top"]["lost"], [])

    def test_cannot_recount_and_missing_candidate(self):
        rows = sample()
        del rows[8]["v63"]
        s, _ = summarize(rows)
        self.assertFalse(s["decision"]["accept"])
        self.assertEqual(s["candidate_errors"], [rows[8]["code"]])
        rows[-1]["pixels"] = rows[0]["pixels"]
        with self.assertRaises(ValueError):
            summarize(rows)
        rows = sample()
        rows[3]["rank"] = 5
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_false_positive_reductions_alone_are_insufficient(self):
        rows = sample()
        for idx in (0, 5, 10):
            rows[idx]["v50"]["short"] = True
        score, _ = summarize(rows)
        self.assertTrue(score["decision"]["previous_rule"])
        self.assertFalse(score["decision"]["accept"])
        rows[20]["labels"] = ["black black n y n y n"] * 3
        rows[20]["v63"]["short"] = True
        rows[10]["v50"]["hair"] = rows[10]["v62"]["hair"] = "#efefef"
        rows[10]["votes"]["v50"] = ["ny"] * 3
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        rows[25]["labels"] = ["black black n y y n n"] * 3
        rows[25]["v50"]["tie"] = True
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_protect_glasses(self):
        rows = sample()
        for n in (0, 5, 10):
            rows[n]["labels"] = ["black black n y n y n"] * 3
            rows[n]["v63"]["short"] = True
        rows[20]["labels"] = ["black black y y n n n"] * 3
        rows[20]["v50"]["glasses"] = True
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_one_title_is_insufficient(self):
        rows = sample()
        for r in rows[:4]:
            r["v50"]["hair"] = r["v62"]["hair"] = "#FFFFFF"
            r["votes"]["v50"] = ["ny"] * 3
        score, _ = summarize(rows)
        self.assertEqual(score["decision"]["hair_gain"], 4)
        self.assertFalse(score["decision"]["accept"])

    def test_tied_color_inconsistent_votes_removed(self):
        rows = sample()
        rows[0]["votes"]["v50"] = ["ny"] * 3
        score, g = summarize(rows)
        self.assertIsNone(g[0]["v50"]["hair"])
        self.assertIsNone(g[0]["v63"]["hair"])
        self.assertEqual(score["paired"]["all"]["v63"], [49, 49])

    def test_excess_false_positives_and_small_support(self):
        rows = sample()
        for idx in (0, 5, 10):
            rows[idx]["labels"] = ["black black n y n y n"] * 3
            rows[idx]["v63"]["short"] = True
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        rows[30]["v63"]["short"] = True
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])
        rows[30]["v63"]["short"] = False
        for r in rows[-5:]:
            r["labels"] = ["black black n y n x n"] * 3
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_bow_gain_not_enough_if_more_extras(self):
        rows = sample()
        for idx in (0, 5, 10):
            rows[idx]["labels"] = ["black black n y n y n"] * 3
            rows[idx]["v63"]["short"] = True
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        rows[8]["bow"] = "#882211"
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])
        for r in rows:
            r["bow"] = None
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])
        rows[3]["bow_votes"] = ["x", "x"]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_no_transfer_of_different_colors(self):
        rows = sample()
        rows[1]["v62"]["hair"] = "#EECCCC"
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_protect_tie_accuracy(self):
        rows = sample()
        for i in (0, 5, 10):
            rows[i]["labels"] = ["black black n y n y n"] * 3
            rows[i]["v63"]["short"] = True
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        rows[20]["v63"]["tie"] = True
        rule = summarize(rows)[0]["decision"]
        self.assertEqual(rule["accuracy_delta"]["tie"], -1)
        self.assertFalse(rule["accept"])
