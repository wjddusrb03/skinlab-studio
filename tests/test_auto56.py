from unittest import TestCase
import numpy as np
from src.inference.sleeves56 import sections
from src.inference.auto56 import decide
from src.inference.atelier56 import build, check_skin
from src.inference.atelier55 import build as old_build
from tests.test_auto55 import dressed, arm
from tests.test_auto51 import audit


def sample(palm="s", wrist=None):
    d = dressed(wrist, skin="#DA9B79", sleeve="#202122")
    meta = dict(
        ends={k: d[k] for k in ("bare", "rolled", "arm_length", "glove", "glove_ink")},
        handwear=d["handwear"],
        measurements={s: arm("ttttssssss", palm) for s in d["handwear"]},
    )
    line = dict(valid=1, fabric=.8, elbow_cloth=.9, upper_cloth=.9, forearm=.03,
                upper_skin=0, edge=None, hand=True, end_cloth=1)
    return d, meta, {s: line.copy() for s in d["handwear"]}


class ProfileTests(TestCase):
    def test_real_edge_and_background(self):
        data = np.empty((100, 50, 3), float)
        data[:50] = [15, 25, 35]
        data[50:] = [237, 186, 150]
        mask = np.ones(data.shape[:2], bool)
        mask[80:] = False
        d = dict(skin="#EDBA96", outer="#0F1923", sleeve="#0F1923")
        skin, cloth, _, _ = sections(data, mask, np.array([25, 0]), np.array([25, 99]), 80, d)
        self.assertTrue(np.all(cloth[:8] == 1))
        self.assertTrue(np.all(skin[10:14] == 1))
        self.assertTrue(np.all(skin[15:] == 0))

    def test_visible_shoulders_and_uncertain_arm(self):
        d, m, p = sample()
        self.assertEqual(decide(d, audit(), m, p)[2], ["fabric_to_wrist"])
        self.assertEqual(decide(d, audit("sleeveless top"), m, p)[2], [])
        p["left"]["upper_skin"] = .35
        self.assertEqual(decide(d, audit(), m, p)[2], [])
        p["left"].update(upper_skin=0, valid=.54)
        self.assertEqual(decide(d, audit(), m, p)[2], [])
        self.assertEqual(m["ends"]["arm_length"], "short")

    def test_cuff_and_fold(self):
        d, m, p = sample()
        for b in p.values():
            b.update(edge=20, forearm=.9, fabric=.1)
        self.assertTrue(decide(d, audit("rolled shirt"), m, p)[0]["rolled"])
        p["left"]["edge"] = 11
        self.assertFalse(decide(d, audit("rolled shirt"), m, p)[0]["rolled"])
        p["right"]["edge"] = 9
        m["ends"]["bare"] = True
        self.assertFalse(decide(d, audit(), m, p)[0]["bare"])

    def test_gloves_need_fingers(self):
        d, m, p = sample("w")
        a = audit("white cuffs")
        self.assertEqual(decide(d, a, m, p)[0]["glove"], "wrist")
        m["measurements"]["left"]["knuckles"] = False
        self.assertIsNone(decide(d, a, m, p)[0]["glove"])

    def test_hidden_hand_in_sleeve(self):
        d, m, p = sample(wrist="wrist")
        m["ends"]["arm_length"] = "long"
        m["measurements"]["left"] = arm("tttttttttt", "d", knuckles=False)
        p["left"]["hand"] = False
        self.assertEqual(decide(d, audit(), m, p)[2], ["hidden_left"])
        self.assertEqual(decide(d, audit(accessory="black glove"), m, p)[2], [])
        self.assertEqual(m["handwear"]["left"]["kind"], "wrist")

    def test_schema_and_uv(self):
        d = dressed(None, top="hoodie")
        after = dict(d, version="5.6", accents=dict(pouch=True))
        out = build(after)
        self.assertEqual(out.size, (64, 64))
        self.assertNotEqual(out.tobytes(), old_build(d).tobytes())
        self.assertEqual(build(d).tobytes(), old_build(d).tobytes())
        out.putpixel((10, 10), (1, 5, 9, 255))
        with self.assertRaises(ValueError):
            check_skin(out, after)
        for bad in [{"pouch": 1}, {"collar": True}, {"ghost": True}, {"strap": "left"}, None]:
            with self.assertRaises(ValueError):
                build(dict(after, accents=bad))
