import sys
import unittest
import copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import hidden_arm as ha
import depth_search as ds


class TestHiddenArm(unittest.TestCase):
    def setUp(self):
        p=np.array([[.25,0,1],[.3,-.15,1.5],[.24,.34,1.4],[.15,0,0],[.15,0,-1],[.15,0,-2],
                    [-.25,0,1],[-.3,.2,.5],[-.35,.4,0],[-.15,0,0],[-.15,0,-1],[-.15,0,-2]])
        self.p=p
        self.uv=np.array([[125,80],[130,30],[124,40],[115,180],[115,220],[115,260],
                          [75,80],[70,130],[70,180],[85,180],[85,220],[85,260]])
        self.rgb=np.zeros((300,200,3))
        self.rgb[50:190,60:140]=.5
        self.rgb[155:165,60:71]=0
        self.rgb[130:190,60:69]=0
        lm=[dict(x=0.,y=0.,z=0.,presence=1.,visibility=1.) for _ in range(33)]
        for key,(x,y) in zip(ds.IDS,self.uv):
            lm[key].update(x=x/200,y=y/300)
        bones={k:dict(pose_head=v.tolist(),pose_tail=v.tolist(),parent=None,
                      pose_rotation=np.eye(3).tolist()) for k,v in zip(ds.NAMES,p)}
        self.d=dict(source='sam3d_mhr',precision_body=dict(image_fit=dict(mask='border')),
                    full_skeleton=dict(bones=bones),world_landmarks=copy.deepcopy(lm),landmarks=lm,
                    image=dict(width=200,height=300),screenshot_wrist_disagreements=['R'],
                    limb_views={str(i):ds.directions(p).tolist() for i in range(4)},
                    automatic_hands=dict(hands=dict(R=dict(adopted=False,candidates=dict(a={},b={})))))

    def auto(self):
        return ha.refine(self.d,dict(R='AUTO'),lambda image:self.rgb)

    def test_auto_and_immutable(self):
        initial=copy.deepcopy(self.d)
        result,review=self.auto()
        self.assertEqual(review['applied'],{'R':'BACK'})
        self.assertEqual(initial,self.d)
        self.assertNotEqual(result['world_landmarks'][16],initial['world_landmarks'][16])
        bones=result['full_skeleton']['bones']
        np.testing.assert_allclose(bones['r_wrist']['pose_rotation'],bones['r_lowarm']['pose_rotation'])

    def test_visible_arm(self):
        self.rgb[120:190,60:80]=.5
        self.assertIs(self.auto()[0],self.d)

    def test_invalid_alternative(self):
        self.rgb[110:130,75:95]=0
        self.assertIs(self.auto()[0],self.d)

    def test_complex_background(self):
        self.rgb[:,0]=1
        self.assertIs(self.auto()[0],self.d)

    def test_guards(self):
        for flag in (dict(edited_indices=[16]),dict(pose_count=2),dict(screenshot_recovered_wrists=['R']),
                     dict(screenshot_wrist_disagreements=[]),dict(limb_views={}),dict(automatic_hands={})):
            data=dict(self.d,**flag)
            self.assertIs(ha.refine(data,dict(R='AUTO'),lambda image:self.fail())[0],data)

    def test_preserve_approved_hand(self):
        self.d['automatic_hands']['hands']['R']['adopted']=True
        self.assertIs(self.auto()[0],self.d)

    def test_missing_image_keeps_manual(self):
        def missing(image):
            raise OSError()
        result,review=ha.refine(self.d,dict(L='NECK',R='AUTO'),missing)
        self.assertEqual(review['applied'],{'L':'NECK'})
        self.assertEqual(review['checks']['R']['reason'],'image_unavailable')

    def test_length_scale_and_mirror(self):
        for i,mode in [(0,'NECK'),(6,'BACK')]:
            q=ha.proposal(self.p,i,mode)
            np.testing.assert_allclose(ds.norm(np.diff(q,axis=0)),ds.norm(np.diff(self.p[i:i+3],axis=0)))
            mirrored=self.p[np.r_[6:12,0:6]]*[-2,2,2]
            np.testing.assert_allclose(ha.proposal(mirrored,6-i,mode),q*[-2,2,2])
        self.assertIsNone(ha.proposal(self.p,6,'NECK'))
        self.assertIsNone(ha.proposal(self.p,0,'BACK'))
