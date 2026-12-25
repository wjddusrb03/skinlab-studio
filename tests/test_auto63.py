from unittest import TestCase
from src.inference.auto63 import rolled_material
from src.inference.atelier63 import build, check_skin, parent
from tests.test_auto61 import arms, design
from eval.hold63.promotion import assess


class GarmentEdges(TestCase):
    def setUp(self):
        self.d=dict(design(),version="6.3",details62={},details63={},rolled=True,
                    outer="#284858",sleeve="#284858",skin="#B96E43")
        self.samples=arms(self.d["outer"])
        self.profiles={}
        for k,s in self.samples.items():
            s["reliable"]=True
            s["arm"][3]["ink"]="#E7D4C0"
            for a in s["arm"][4:]:
                a["ink"]=self.d["skin"]
            self.profiles[k]=dict(upper_skin=.02,forearm=.71,end_cloth=.12,wrist_skin=.41)
        self.pose=dict(joints=dict(left=[[0],[10],[2]],right=[[0],[0],[9]]))

    def trial(self,words="jacket with rolled sleeves"):
        return rolled_material(self.d,self.pose,self.samples,self.profiles,words)

    def test_distinct_lining(self):
        self.assertEqual(self.trial(),(self.d["outer"],"#E7D4C0"))
        self.samples["right"]["arm"][3]["ink"]=self.d["skin"]
        self.assertIsNone(self.trial()[1])
        self.samples["left"]["arm"][0]["ink"]=None
        self.assertIsNone(self.trial())

    def test_no_false_roll(self):
        self.assertIsNone(self.trial("jacket with short sleeves"))
        self.profiles["left"]["forearm"]=.18
        self.assertIsNone(self.trial())

    def test_suspender_requires_cross_and_contrast(self):
        words="shirt with rolled-up sleeves and suspenders"
        self.d.update(outer="#27231C",tie=None,bow=None)
        self.assertEqual(self.trial(words),("#284858",None))
        self.pose["joints"]["right"][2][0]=1
        self.assertIsNone(self.trial(words))

    def test_reconstruction(self):
        self.d["details63"]["turnback"]="#E7D4C0"
        pic=build(self.d)
        check_skin(pic,self.d)
        pic.putpixel((10,11),(0,0,0,255))
        with self.assertRaises(ValueError):
            check_skin(pic,self.d)
        for invalid in ({"dial":"left"},{"turnback":123},{"unknown":True}):
            with self.assertRaises(ValueError):
                parent(dict(self.d,details63=invalid))

    def test_rare_gate(self):
        records={f"{p}{i:03d}":{v:dict(rolled=i<4,glove=i in (3,6),band=i in (2,5))
                for v in ("v62","v63")} for p in "UDL" for i in range(1,7 if p=="U" else 5)}
        self.assertTrue(assess(records)["rare_pass"])
        records["U004"]["v63"]["rolled"]=True
        self.assertFalse(assess(records)["rare_pass"])
