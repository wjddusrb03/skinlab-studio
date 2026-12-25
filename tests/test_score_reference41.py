import unittest

from scripts.score_reference41 import aggregate, colors, consensus, score


class TestReferenceScores(unittest.TestCase):
    def setUp(self):
        self.base = dict(
            hair="dark blonde", top="tan robe with crimson hem", accessory="none", headwear="none"
        )
        self.row = dict(
            code="a",
            annotations=["yellow beige/red y", "yellow red y", "brown red n"],
            baseline=self.base,
            info=dict(self.base, accessory="eyeglasses"),
        )

    def test_families(self):
        self.assertEqual(colors("silver and navy-blue"), ["blue", "gray"])
        self.assertEqual(colors("braided, straight with bangs"), [])
        self.assertEqual(colors("jet black, purple-tinted"), ["black", "purple"])

    def test_independent_majority(self):
        result = score([self.row])
        self.assertEqual(result[0]["reference"], dict(hair=["yellow"], top=["red"], glasses=True))
        self.assertEqual(aggregate(result, "before")["wearing"], [0, 1])
        self.assertEqual(aggregate(result)["wearing"], [1, 1])
        self.assertEqual(aggregate(result)["without"], [0, 0])
        self.assertEqual(aggregate(result)["both"], [1, 1])
        self.assertEqual(aggregate(result)["both_first"], [0, 1])

    def test_unknown_and_abstention(self):
        ambiguous = dict(self.row, annotations=["x black n", "red black n", "yellow black n"])
        result = score([ambiguous])
        self.assertEqual(aggregate(result)["hair"], [0, 0])
        self.assertEqual(aggregate(result)["both"], [0, 0])
        self.assertEqual(aggregate(result)["top"], [0, 1])
        self.assertEqual(aggregate(result)["without"], [0, 1])
        missing = dict(self.row, info=dict(self.base, hair="unknown"))
        self.assertEqual(aggregate(score([missing]))["hair"], [0, 1])

    def test_reject_bad_labels_and_repeated_keys(self):
        with self.assertRaises(ValueError):
            consensus(["red blue y"] * 2)
        with self.assertRaises(ValueError):
            consensus(["red bluee y"] * 3)
        with self.assertRaises(ValueError):
            score([self.row, self.row])


if __name__ == "__main__":
    unittest.main()
