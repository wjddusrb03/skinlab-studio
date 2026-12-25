from unittest import TestCase
from unittest.mock import patch
import numpy as np
from src.inference.pilot63 import opening, fasteners, paint, refine, arm_fabric, visible_lining, tucked_hand
from src.inference.finish import audit
from src.inference.consistency63 import review_flags, sleeve_review, describe
from tests.test_auto61 import design


class TorsoPanel(TestCase):
    def setUp(self):
        self.valid=np.ones((95,100),bool)
        self.im=np.full((95,100,3),[35.,85.,92.])
        self.design=dict(design(),outer="#23555C",skin="#BF795B",tie=None,bow=None,high_collar=False,
                         version="6.3",details62={},details63={})

    def test_two_cloth_edges(self):
        patch=self.im,self.valid
        self.im[:,41:60]=[246.,225.,194.]
        self.assertEqual(opening(patch,self.design),"#F6E1C2")
        self.valid[52:82]=False
        self.assertIsNone(opening(patch,self.design))

    def test_reject_tie_and_skin(self):
        self.im[:,41:60]=[191.,121.,91.]
        self.assertIsNone(opening((self.im,self.valid),self.design))
        self.im[:,41:60]=[246.,225.,194.]
        self.design["tie"]="#F6E1C2"
        self.assertIsNone(opening((self.im,self.valid),self.design))

    def test_paired_tracks(self):
        self.im[:]=[230.,215.,197.]
        self.im[:,15:24]=[28.,30.,32.]
        self.assertIsNone(fasteners((self.im,self.valid),"#E6D7C5"))
        self.im[:,72:81]=[28.,30.,32.]
        self.assertEqual(fasteners((self.im,self.valid),"#E6D7C5"),"#1C1E20")
        self.im[:,33:67]=0
        self.assertIsNone(fasteners((self.im,self.valid),"#E6D7C5"))

    def test_cuff_offset_and_single_outlier(self):
        cloth,skin,ink="#425D80","#DB8458","#F0DEC0"
        tracks={k:dict(reliable=True,arm=[dict(ink=c) for c in
                     [cloth]*n+[ink]+[skin]*(9-n)]) for k,n in [("left",3),("right",4)]}
        info={k:dict(upper_skin=.04,forearm=.75,wrist_skin=.64) for k in tracks}
        self.assertEqual(visible_lining(tracks,cloth,skin),ink)
        tracks["right"]["arm"][2]["ink"]=skin
        self.assertEqual(arm_fabric(tracks,info,skin),cloth)
        tracks["left"]["arm"][1]["ink"]=skin
        self.assertIsNone(arm_fabric(tracks,info,skin))
        tracks["right"]["arm"][4]["ink"]=skin
        self.assertIsNone(visible_lining(tracks,cloth,skin))

    def test_closed_fist_needs_two_light_cuffs(self):
        samples={k:dict(reliable=True,palm=dict(ink=color,dark=dark,skin=.03,light=1-dark))
                 for k,color,dark in [("left","#202023",.88),("right","#CECECE",.07)]}
        a={"local55":{"measurements":samples},"description":{"hair":"bob"}}
        info={"profiles":{k:dict(end_cloth=.75,wrist_skin=.06) for k in samples}}
        d=dict(self.design,tie="#9C2934",rolled=False,top="shirt",arm_length="long",
               cloth="#252727",glove=None,handwear={k:dict(kind=None,ink=None) for k in samples})
        marks={}
        with patch("src.inference.pilot63.white_fold",side_effect=[True,False]), patch("src.inference.pilot63.cream",return_value=None):
            tucked_hand(None,d,a,None,info,marks)
        self.assertFalse(marks)
        with patch("src.inference.pilot63.white_fold",return_value=True):
            tucked_hand(None,d,a,None,info,marks)
        self.assertEqual(d["glove"],"wrist")
        self.assertTrue(all(h["ink"]==marks["ivory"] for h in d["handwear"].values()))

    def test_partial_image_does_not_mutate(self):
        a={"description":{"framing":"partial"}}
        result,marks=refine(None,self.design,a,{},None)
        self.assertIs(result,self.design)
        self.assertFalse(marks)
        self.assertFalse(review_flags(result,a,marks))

    def test_atlas_round_trip(self):
        before=paint(self.design,{})
        for k in ("lapels","webbing"):
            img=paint(self.design,{k:"#E6D7C5"})
            self.assertNotEqual(img.tobytes(),before.tobytes())
            self.assertEqual(img.size,(64,64))
            self.assertFalse(any(audit(img)[f] for f in ("base_gaps","unused","partial_outer")))

    def test_review_uses_tracked_arms_and_final_design(self):
        a=dict(local63=dict(profiles={"left":{}}),
               local55=dict(measurements={"left":{"reliable":True}}))
        d=dict(rolled=True,handwear={"right":{"kind":"band"}})
        review=sleeve_review(d,a,{"webbing":"#393735"})
        self.assertEqual(review["tracked"],["왼팔"])
        self.assertEqual(review["handwear"],["오른팔 손목 장식"])
        self.assertIn("걷은 긴소매",describe(dict(sleeve_review=review)))

    def test_recognized_straps_suppress_warning(self):
        with patch("src.inference.consistency63.hints",return_value="white shirt with suspenders"):
            a=dict(description=dict(framing="full"),local63=dict(ends={}))
            self.assertIn("멜빵",review_flags(self.design,a,{}))
            self.design["details63"]={"straps":True}
            self.assertNotIn("멜빵",review_flags(self.design,a,{}))
