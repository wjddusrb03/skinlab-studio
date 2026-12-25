from unittest import TestCase
import numpy as np
from src.inference.pilot62 import edge, folds, layers, refine, paint, angled_tie, crossing
from src.inference.atelier62 import build
from src.inference.atelier41 import identify
from tests.test_auto61 import design, arms
from src.inference.consistency62 import review_flags


class ArmProfile(TestCase):
    def setUp(self):
        self.d = dict(design(),version="6.2",details62={},rolled=False, glove=None, skin="#D3A481",
                      sleeve="#265386", outer="#265386", arm_length="long")
        self.s = arms(self.d["sleeve"])
        self.p = {}
        for k,s in self.s.items():
            s["reliable"]=True
            self.p[k]=dict(wrist_skin=.75, elbow_cloth=.86, upper_skin=.08,
                           forearm=.74, end_cloth=.02)
            for a in s["arm"][6:]:
                a.update(ink=self.d["skin"])

    def test_bilateral(self):
        d=self.d
        self.assertTrue(folds(d,self.s,self.p,"blue blazer"))
        self.assertFalse(folds(d,self.s,self.p,"long dress"))
        self.assertFalse(folds(dict(d,glove="long"),self.s,self.p,"blue coat"))
        self.assertFalse(folds(dict(d,arm_length="short"),self.s,self.p,"shirt"))
        self.assertFalse(folds(dict(d,details60={"long":True}),self.s,self.p,"shirt"))
        self.assertFalse(folds(dict(d,details62={"length":True}),self.s,self.p,"shirt"))

    def test_missing_side(self):
        for k in ["left","right"]:
            p={k:self.p[k]}
            self.assertTrue(folds(self.d,self.s,p,"blue jacket"))
            self.assertFalse(folds(self.d,self.s,p,"blue"))
            self.assertFalse(folds(self.d,self.s,{k:dict(p[k],end_cloth=.47)},"shirt"))

    def test_one_wrist_is_not_an_exposed_forearm(self):
        for k in self.s:
            for i in (6,7,8):
                self.s[k]["arm"][i]["ink"]=self.d["sleeve"]
            self.assertIsNone(edge(self.d,self.s[k],self.p[k]))
        self.assertFalse(folds(self.d,self.s,self.p,"blue shirt"))

    def test_occlusion_abstains(self):
        self.assertIsNone(edge(self.d,dict(self.s["left"],reliable=False),self.p["left"]))
        self.assertIsNone(edge(self.d,dict(self.s["left"],arm=[]),self.p["left"]))
        self.assertIsNone(edge(self.d,self.s["left"],dict(self.p["left"],forearm=.12)))

    def test_diagonal_tie_needs_adjacent_shirt(self):
        d=dict(self.d,top="shirt",outer="#591929",tie="#932131")
        valid=np.ones((95,100),bool)
        art=np.full((95,100,3),[38.,83.,134.])
        self.assertIsNone(angled_tie(d,self.s,(art,valid),"shirt"))
        for y in range(95):
            x=30+y//6
            art[y,x:x+12]=[89.,25.,41.]
        colors=angled_tie(d,self.s,(art,valid),"shirt")
        self.assertEqual(tuple(v.upper() for v in colors),("#265386","#591929"))
        self.assertIsNone(angled_tie(d,self.s,(art,valid),"shirt under vest"))
        valid[:,0:42]=False
        self.assertIsNone(angled_tie(d,self.s,(art,valid),"shirt"))

    def test_crossed_arms_need_covered_upper_arms(self):
        pose=dict(joints=dict(left=[[0],[150],[30]],right=[[0],[30],[150]]))
        d=dict(self.d,outer=self.d["skin"])
        for m in self.s.values():
            m["arm"][5]["ink"]=d["skin"]
        self.assertEqual(crossing(d,pose,self.s,self.p,"shirt").upper(),d["sleeve"])
        self.assertIsNone(crossing(d,pose,self.s,self.p,"short-sleeve shirt"))
        pose["joints"]["left"][2]=[180]
        self.assertIsNone(crossing(d,pose,self.s,self.p,"shirt"))

    def test_review_disagreements(self):
        a=dict(description=dict(framing="full",top="shirt with rolled-up sleeves",accessory="gold watch"),
               local62=dict(ends=self.d,handwear={}))
        self.assertEqual(review_flags(self.d,a,{}),["걷은 소매","손목시계"])
        fixed=dict(self.d,rolled=True,handwear={"left":{"kind":"band"}})
        self.assertEqual(review_flags(fixed,a,{"fold":True}),[])
        a["description"]["framing"]="upper"
        self.assertEqual(review_flags(self.d,a,{}),[])

    def test_skin_as_sleeve(self):
        a=dict(description=dict(framing="full",top="jacket",accessory=""),
               local62=dict(ends=self.d,handwear={}))
        self.assertIn("소매에 섞인 피부색",review_flags(dict(self.d,sleeve=self.d["skin"]),a,{}))
        self.assertEqual(review_flags(self.d,a,{}),[])

    def test_neutral(self):
        d,m=refine(None,self.d,{},None,{})
        self.assertEqual(m,{})
        self.assertEqual(identify(paint(d,m)),identify(build(self.d)))
        copy=layers(dict(d,version="6.2",details62={}),{})
        copy["details61"]["test"]=True
        self.assertEqual(d["details61"],{})
