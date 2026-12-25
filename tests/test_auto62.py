from unittest import TestCase
from src.inference.auto62 import continuity, turn, boundary, shadow
from src.inference.atelier62 import parent, build, check_skin
from tests.test_auto61 import arms, design
from eval.hold62.promotion import assess


class WristEdges(TestCase):
    def setUp(self):
        self.d = dict(design(), version="6.2", details62={}, rolled=True,
                      sleeve="#385B96", skin="#D59572")
        self.a = arms(self.d["sleeve"])
        self.p = {}
        for k,s in self.a.items():
            s["reliable"]=True
            self.p[k]=dict(end_cloth=.81, elbow_cloth=.84, wrist_skin=.02,
                           upper_skin=.05, forearm=.06, hand=True)

    def test_symmetric_fabric_to_wrist(self):
        d=self.d
        d["features"]["contrast_cuffs"]=True
        d.update(glove="wrist",glove_ink="#F0E8EA")
        for h in d["handwear"].values():
            h.update(kind="wrist",ink=d["glove_ink"])
        boundary(d,self.a,self.p,"shirt",d["details62"])
        self.assertFalse(d["rolled"])
        self.assertNotIn("contrast_cuffs",d["features"])
        self.assertEqual(d["glove"], "wrist")
        self.assertTrue(d["details62"]["length"])
        pic=build(d)
        check_skin(pic,d)
        pic.putpixel((10,11),(0,0,0,255))
        with self.assertRaises(ValueError):
            check_skin(pic,d)

    def test_occlusion_and_explicit_roll(self):
        d=self.d
        boundary(d,self.a,self.p,"rolled sleeves",d["details62"])
        self.assertTrue(d["rolled"])
        self.a["right"]["reliable"]=False
        boundary(d,self.a,self.p,"",d["details62"])
        self.assertTrue(d["rolled"])
        self.a["right"]["reliable"]=True
        for i in range(5,9):
            self.a["right"]["arm"][i]["ink"]=None
        self.assertFalse(continuity(self.a["right"],self.p["right"],d))

    def test_distinct_elbow_and_forearm(self):
        d=self.d
        s=self.a["left"]
        p=dict(self.p["left"],forearm=.87, wrist_skin=.75, end_cloth=.04)
        self.assertFalse(turn(s,p,d))
        for patch in s["arm"][6:]:
            patch["ink"]=d["skin"]
        self.assertTrue(turn(s,p,d))
        self.assertFalse(turn(s,dict(p,elbow_cloth=.26),d))
        self.assertFalse(continuity(s,p,d))

    def test_visible_hands_and_glove_boundary(self):
        d=dict(self.d,top="coat",glove="wrist",rolled=False,sleeve="#2D2930")
        for k,s in self.a.items():
            d["handwear"][k]["kind"]="wrist"
            s["arm"][-1]["ink"]=s["palm"]["ink"]=d["sleeve"]
        self.assertFalse(shadow(d,self.a,self.p,"coat"))
        self.p["left"]["hand"]=False
        self.assertTrue(shadow(d,self.a,self.p,"coat"))
        self.assertFalse(shadow(d,self.a,self.p,"black gloves"))
        self.a["right"]["arm"][-1]["ink"]="#DEDCDC"
        self.assertFalse(shadow(d,self.a,self.p,"coat"))

    def test_invalid_detail(self):
        for m in ({"length":True},{"shadow":1},{"chest":"middle"},{"watch":"left"},
                  {"temples":"#ffff"},{"invalid":True}):
            with self.assertRaises(ValueError):
                parent(dict(self.d,details62=m))

    def test_rare_gate(self):
        rows={}
        for k,n in zip("UAL",[6,4,4]):
            for i in range(1,n+1):
                data=dict(rolled=i in (1,2,4),glove=i in (2,3),band=i in (1,6))
                rows[f"{k}{i:03d}"]=dict(v61=data,v62=data.copy())
        self.assertTrue(assess(rows)["rare_pass"])
        rows["U003"]["v62"]["rolled"]=True
        self.assertFalse(assess(rows)["rare_pass"])
