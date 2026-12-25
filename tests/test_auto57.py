from unittest import TestCase
import numpy as np
from src.inference.neck57 import morphology, window
from src.inference.auto57 import arm_rules
from src.inference.atelier57 import build, check_skin, parent
from src.inference.atelier56 import build as previous
from tests.test_auto55 import dressed
from tests.test_auto56 import sample
from tests.test_auto51 import audit


class RibbonTests(TestCase):
    def test_distinguish_loop_and_strip(self):
        patch = np.zeros((72, 68), bool)
        patch[12:41, 31:37] = True
        self.assertEqual(morphology(patch)["tails"], 0)
        patch[21:41, 28:40] = True
        patch[21:41, 32:36] = False
        patch[9:15, 21:47] = True
        self.assertGreaterEqual(morphology(patch)["wings"], 6)
        self.assertGreaterEqual(morphology(patch)["tails"], 10)
        self.assertEqual(morphology(patch), morphology(patch[:, ::-1]))

    def test_no_evidence(self):
        for fill in (0, 1):
            self.assertFalse(morphology(np.full((72, 68), fill, dtype=bool)))
        self.assertIsNone(window(None, {}))

    def test_guard_single_glove(self):
        d, m, p = sample(wrist="wrist")
        d.update(arm_length="long", accents={})
        hands = m["measurements"]
        hands["left"]["confidence"] = .5
        self.assertEqual(arm_rules(d, audit(accessory="one glove"), p, hands), [])
        self.assertEqual(arm_rules(d, audit(), p, hands), ["obscured_palm"])
        self.assertIsNone(d["handwear"]["left"]["kind"])

    def test_require_both_sleeves(self):
        d, m, p = sample()
        d.update(bare=True, accents={})
        text = audit("blue cap sleeves")
        hands = m["measurements"]
        p["right"]["valid"] = .5
        self.assertFalse(arm_rules(d, text, p, hands))
        p["right"]["valid"] = 1
        self.assertEqual(arm_rules(d, text, p, hands), ["covered_cap"])
        self.assertFalse(d["bare"])

    def test_legacy_and_integrity(self):
        d = dict(dressed(None), version="5.6", accents={})
        after = dict(d, version="5.7", finishing={})
        skin = build(after)
        self.assertEqual(previous(d).tobytes(), skin.tobytes())
        self.assertEqual(previous(d).tobytes(), build(d).tobytes())
        skin.putpixel((10, 10), (20, 40, 80, 255))
        with self.assertRaises(ValueError):
            check_skin(skin, after)

    def test_incompatible_details(self):
        d = dict(dressed(None), version="5.7", accents={})
        for k, v in [("unknown", True), ("short_pair", []), ("watch", "left"),
                     ("ribbon", "#111111"), ("lining", "#333333"), ("waves", True)]:
            with self.assertRaises(ValueError):
                parent(dict(d, finishing={k: v}))
