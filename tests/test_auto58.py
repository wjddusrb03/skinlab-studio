from unittest import TestCase
import numpy as np
from eval.hold58.promotion import assess
from src.inference.atelier58 import build, check_skin, parent
from src.inference.atelier57 import build as before
from src.inference.auto58 import adjust
from src.inference.fabric58 import narrow_piping, pale_cuff, band_pair
from tests.test_auto55 import dressed, arm
from tests.test_auto56 import sample
from tests.test_auto51 import audit


class ClothingTest(TestCase):
    def test_distinct_bands(self):
        arms = {s:np.array([[x,5],[x,30],[x,80]]) for s,x in (("left",25),("right",75))}
        pix = np.zeros((110,100,3),float)
        mask = np.ones((110,100),bool)
        samples = {s:arm("ssssssssww","s") for s in arms}
        pix[68:79,:50] = 220
        self.assertIsNone(band_pair(pix,mask,arms,samples))
        pix[68:79,50:] = 220
        self.assertEqual(len(band_pair(pix,mask,arms,samples)),2)
        self.assertIsNone(pale_cuff(pix,mask,arms["left"]))
        pix[30:80] = 230
        self.assertIsNone(band_pair(pix,mask,arms,samples))
        self.assertIsNotNone(pale_cuff(pix,mask,arms["left"]))
        self.assertIsNone(pale_cuff(pix,~mask,arms["left"]))

    def test_piping_requires_two_edges(self):
        pix = np.zeros((200,80,3),float)
        mask = np.ones((200,80),bool)
        pix[:,4:6] = 240
        self.assertFalse(narrow_piping(pix,mask))
        pix[:,-6:-4] = 240
        self.assertTrue(narrow_piping(pix,mask))
        self.assertFalse(narrow_piping(pix,~mask))
        pix[:] = 240
        self.assertFalse(narrow_piping(pix,mask))

    def test_exposed_elbow(self):
        d, m, p = sample()
        d.update(rolled=True,arm_length="long",finishing={},accents={})
        for line in p.values():
            line.update(edge=18, forearm=.82)
        text = audit("short sleeves")
        p["left"]["valid"] = .3
        self.assertFalse(adjust(d,text,p,m["measurements"]))
        p["left"]["valid"] = .9
        self.assertEqual(adjust(d,text,p,m["measurements"]),["short_hem"])
        self.assertFalse(d["rolled"])
        self.assertEqual(d["arm_length"],"short")

    def test_white_cuffs_exposed_palms(self):
        d, m, p = sample(wrist="wrist")
        d.update(arm_length="long",finishing={},accents={})
        for line in p.values():
            line.update(forearm=.46)
        hands = {s:arm("tttttwwsss","s") for s in p}
        self.assertEqual(adjust(d,audit("long shirt with white cuffs"),p,hands),["palm","turned_cuff"])
        self.assertFalse(d["glove"])
        self.assertTrue(d["rolled"])

    def test_legacy_and_pixels(self):
        d = dict(dressed(None),version="5.7",accents={},finishing={})
        after = dict(d,version="5.8",tailoring={})
        skin = build(after)
        self.assertEqual(before(d).tobytes(),skin.tobytes())
        skin.putpixel((10,10),(20,40,80,255))
        with self.assertRaises(ValueError):
            check_skin(skin,after)
        for marks in (dict(unused=True),dict(opera="left"),dict(welt="#F4EFE0"),dict(bands={})):
            with self.assertRaises(ValueError):
                parent(dict(after,tailoring=marks))

    def test_rare_gate(self):
        records = {f"{p}{i:03d}":{v:dict(rolled=i<=4,glove=i in (4,6),band=i in (2,5))
                   for v in ("v57","v58")} for p,n in zip("UTL",[6,4,4]) for i in range(1,n+1)}
        self.assertTrue(assess(records)["rare_pass"])
        records["U006"]["v58"]["rolled"] = True
        self.assertFalse(assess(records)["rare_pass"])
