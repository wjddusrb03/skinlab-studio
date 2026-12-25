"""Independent sample handling and acceptance checks for the paired audit."""

from pathlib import Path
import json
import tempfile
import unittest

from scripts.score_holdout43 import grade, summarize, verify_inputs


def item(n):
    design = dict(hair="#000000", top="#ffffff", glasses=False, tie=False, short=False, skirt=False)
    return dict(
        code=str(n),
        pixels=str(n),
        sha256=str(n),
        rank=21 + n // 5,
        labels=["black white n y n n n"] * 3,
        info=dict(hair="black", top="white", framing="full", headwear="", accessory=""),
        framing="full",
        v42=design,
        v43=design.copy(),
        votes=dict(v42=["yy"] * 3, v43=["yy"] * 3),
    )


class TestPaired(unittest.TestCase):
    def test_hidden_eyewear(self):
        r = item(0)
        r["labels"] = ["black white x y n n n"] * 3
        ref = grade(r)
        self.assertIsNone(ref["v43"]["all"])
        self.assertTrue(ref["v42"]["both"])
        self.assertIsNone(ref["caption"]["matches"]["glasses"])
        r["labels"][2] = "black white y y n n n"
        self.assertIsNone(grade(r)["v42"]["glasses"])
        r["labels"][1] = "black white y y n n n"
        self.assertFalse(grade(r)["v42"]["glasses"])

    def test_same_swatch_cannot_vote_twice(self):
        r = item(0)
        r["votes"]["v43"] = ["yn", "yn", "yy"]
        self.assertIsNone(grade(r)["v42"]["top"])
        self.assertIsNone(grade(r)["v43"]["top"])
        r["v43"]["top"] = "#102030"
        self.assertTrue(grade(r)["v42"]["top"])
        self.assertFalse(grade(r)["v43"]["top"])

    def test_seen_picture_guard(self):
        rows = [item(n) for n in range(50)]
        rows[1]["pixels"] = "0"
        with self.assertRaises(ValueError):
            summarize(rows)
        with self.assertRaises(ValueError):
            verify_inputs({"files": {"a": "seen"}}, ["seen"])
        with tempfile.TemporaryDirectory() as path:
            f = Path(path) / "x"
            f.write_text(json.dumps({"any": "data"}))
            with self.assertRaises(ValueError):
                verify_inputs({"files": {str(f): "old"}}, [])

    def test_two_titles_and_failure_veto(self):
        rows = [item(n) for n in range(50)]
        for i in (0, 1):
            rows[i]["v42"]["skirt"] = True
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])
        rows[10]["v42"]["skirt"] = True
        self.assertTrue(summarize(rows)[0]["decision"]["accept"])
        del rows[15]["v43"]
        self.assertFalse(summarize(rows)[0]["decision"]["accept"])

    def test_both_colors_cannot_decrease(self):
        rows = [item(n) for n in range(50)]
        for i in (0, 6, 12):
            rows[i]["v42"]["short"] = True
        rows[23]["v43"]["top"] = "#acbdef"
        rows[23]["votes"]["v43"] = ["yn"] * 3
        report = summarize(rows)[0]
        self.assertGreater(report["decision"]["net"], 0)
        self.assertFalse(report["decision"]["accept"])
