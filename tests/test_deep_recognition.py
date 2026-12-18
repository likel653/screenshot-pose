"""Offline checks for the optional deep screenshot profile."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import depth_search as ds
import hand3d
import precision


class DeepBody(unittest.TestCase):
    def setUp(self):
        self.p = np.tile([[0.,0.,0.],[1.,.1,0.],[2.,.2,0.]],(4,1))
        self.views = np.repeat(self.p[None],9,axis=0)
        self.views[:,1,1] = .2
        self.views[:,2,1] = .4
        self.uv = self.p[:,[0,2]]*100
        self.weights = np.ones(12)

    def solve(self):
        return ds.consensus_refine(self.p,self.views,self.uv,self.weights)

    def test_preserve_bone_lengths_and_roots(self):
        result,applied = self.solve()
        self.assertEqual(applied,list(ds.PARTS))
        self.assertGreater(result[1,1],self.p[1,1])
        np.testing.assert_allclose(result[::3],self.p[::3])
        np.testing.assert_allclose(ds.norm(result[ds.START+1]-result[ds.START]),
                                   ds.norm(self.p[ds.START+1]-self.p[ds.START]))

    def test_no_flip_and_no_weak_limb(self):
        self.views[:,:3,1] *= -1
        self.weights[4]=.2
        self.uv[7] = [0,100]
        result,applied=self.solve()
        self.assertEqual(applied,['LEG_R'])
        np.testing.assert_array_equal(result[:9],self.p[:9])

    def test_offset_fallback_when_joint_projection_reverses(self):
        xy=np.array([[250+i*20,500] for i in range(12)],float)
        lm=[dict(x=.5,y=.5,visibility=1.,presence=1.) for _ in range(33)]
        for index,(x,y) in zip(precision.IDS,xy):
            lm[index]['x']=x/1000
        ref=dict(landmarks=lm,reference_2d_source='rtmw_384x288')
        links=np.tile([1.,0.,0.],(8,1))
        rows={k:(xy,links) for k in ('original','tight','wide','mirror','context','shift_l')}
        args=(rows,ref,(1000,1000),(0,0,1000,1000))
        self.assertTrue(precision.choose_deep_body(*args)['offset_review'])
        lm[precision.IDS[2]]['x']=.2
        fallback=precision.choose_deep_body(*args)
        self.assertEqual(fallback['offset_fallback'],'projection_conflict')
        self.assertNotIn('shift_l',fallback['candidates'])

    def test_disagreement(self):
        self.views[:4,1,1]=2
        self.assertNotIn('ARM_L',self.solve()[1])


class DeepHands(unittest.TestCase):
    def setUp(self):
        self.loc=dict(span=100,width=100,height=100,refs=[[50,50]]*21,scores=[.9]*21)

    def hand(self,gap=0,flip=False):
        return dict(frame=np.diag([1,-1,-1] if flip else [1,1,1]),
                    world=np.arange(63).reshape(21,3),landmarks=np.full((21,2),.5+gap),
                    crop_selection=dict(chosen=0,candidates=[dict(reference=dict(error=v)) for v in (.05,.02,.02,0.)]))

    def choose(self,alt,other='WILOR'):
        old=self.hand(.05)
        peer=self.hand()
        candidates={'HAMER':old,other:peer}
        banks={'HAMER':[(0,old),(3,alt)],other:[(0,peer),(1,peer)]}
        chosen,report=precision.joint_crops(candidates,banks,self.loc)
        self.assertEqual(old['crop_selection']['chosen'],0)
        return chosen['HAMER']['crop_selection']['chosen']

    def test_joint_win(self):
        self.assertEqual(self.choose(self.hand()),3)

    def test_no_reversal_no_same_family_vote(self):
        self.assertEqual(self.choose(self.hand(flip=True)),0)
        self.assertEqual(self.choose(self.hand(),'HAMER_TEXTURE'),0)

    def test_uncertain_fingertips_preserve_default(self):
        hand=self.hand(.05)
        hand['crop_selection']['candidates'][3]['reference']=None
        peer=self.hand()
        proposed,report=precision.joint_crops({'HAMER':hand,'WILOR':peer},
                {'HAMER':[(0,hand),(3,self.hand())],'WILOR':[(0,peer)]},self.loc)
        self.assertFalse(report['applied'])
        self.assertIs(proposed['HAMER'],hand)

    def test_missing_evidence(self):
        self.loc['refs']=None
        self.assertEqual(self.choose(self.hand()),0)

    def test_new_crops_cannot_rescue_untrusted_detection(self):
        class Session:
            review_variants={}
            def infer(self,*args):
                return [dict(crop_candidates=[{}]*4)]
        base=dict(image=dict(path='unused'))
        with patch.object(hand3d,'hand_box',return_value=self.loc), patch.object(
                hand3d,'observation',side_effect=[ValueError('invalid'),ValueError('invalid')]+
                [dict(localization=dict(source=hand3d.REGIONAL_SOURCE)) for _ in range(3)]):
            _,reports=hand3d.refine(base,'HAMER',Session(),sides=('L',))
        self.assertFalse(reports['L']['adopted'])
        self.assertFalse(Session.review_variants)
