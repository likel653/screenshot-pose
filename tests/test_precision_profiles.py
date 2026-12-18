"""Regression tests for the still-image precision path. No downloads or GPU."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import precision as p
import target_profile as profile
import hand3d
import source_fit_math as fit
import review_data


class BodyTests(unittest.TestCase):
    def setUp(self):
        self.ref=dict(landmarks=[dict(x=.5,y=.5,visibility=1.,presence=1.) for _ in range(33)],
                      reference_2d_source='rtmw_384x288')
        self.xyz=np.tile([1.,0.,0.],(8,1))
        self.points=np.full((12,2),500.)
    def select(self,**extra):
        rows={'original':(self.points+10,self.xyz)}
        rows.update(extra)
        return p.choose_body(rows,self.ref,(1000,1000),(0,0,1000,1000))
    def test_clear_gain(self):
        self.assertEqual(self.select(wide=(self.points,self.xyz))['selected'],'wide')
    def test_no_switch_on_tie_or_mirror(self):
        self.assertEqual(self.select(wide=(self.points+10,self.xyz),mirror=(self.points,self.xyz))['selected'],'original')
    def test_no_bystander(self):
        report=self.select(wide=(self.points+200,self.xyz))
        self.assertIn('rejected',report['candidates']['wide'])
    def test_weak_evidence(self):
        self.ref['wholebody']=[dict(confidence=.1)]*133
        self.assertEqual(self.select(wide=(self.points,self.xyz))['selected'],'original')
    def test_reversal_not_hidden_by_other_links(self):
        self.xyz[3]=[0,0,1]
        flipped=self.xyz.copy()
        flipped[3]*=-1
        report=self.select(wide=(self.points,flipped))
        self.assertEqual(report['selected'],'original')
        self.assertEqual(report['candidates']['wide']['blocked_links'],[3])
        self.assertEqual(report['review_parts'],['ARM_R'])
        self.assertIn('depth_ARM_R',[i['id'] for i in review_data.issues(dict(precision_body=report))])

    def test_two_depth_clusters(self):
        alt=self.xyz.copy()
        alt[4]=[0,0,-1]
        directions=dict(original=self.xyz,tight=self.xyz,wide=alt,mirror=alt)
        self.assertEqual(p.link_guard(directions,'wide')[0],[4])
        directions['tight']=alt
        self.assertFalse(p.link_guard(directions,'wide')[0])

    def test_side_restoration(self):
        names=json.loads(Path(p.__file__).with_name('sam_geometry.json').read_text(encoding='utf8'))['names']
        points=np.arange(140,dtype=float).reshape(1,70,2)
        raw=dict(joints=np.arange(381,dtype=float).reshape(1,127,3),keypoints_pixels=points)
        original,d=p.evidence(raw,names,600)
        mirror,f=p.evidence(raw,names,600,True)
        np.testing.assert_allclose(mirror[:,0],599-original[p.SWAP,0])
        np.testing.assert_allclose(mirror[:,1],original[p.SWAP,1])
        np.testing.assert_allclose(f,d*[ -1,1,1])


class HandTests(unittest.TestCase):
    def setUp(self):
        self.loc=dict(span=100,width=100,height=100,refs=[[.5,.5]]*21,scores=[.9]*21)
    def hand(self,gap=0,flip=False):
        return dict(frame=np.diag([-1,-1,1] if flip else [1,1,1]),world=np.arange(63).reshape(21,3),
                    landmarks=np.full((21,2),.005+gap))
    def choose(self,**hands):
        return p.rank_hands(hands,self.loc)[0]
    def test_singleton_not_applied(self):
        self.assertIsNone(self.choose(WILOR=self.hand()))
    def test_divergent_palms(self):
        self.assertIsNone(self.choose(HAMER=self.hand(),WILOR=self.hand(flip=True)))
    def test_texture_is_not_an_independent_vote(self):
        hand=self.hand()
        hand['frame']=np.diag([1,-1,-1])
        self.assertIsNone(self.choose(HAMER=self.hand(),HAMER_TEXTURE=self.hand(),WILOR=hand))

    def test_reject_only_reversed_candidate(self):
        hand=self.hand()
        hand['frame']=np.diag([1,-1,-1])
        self.assertIn(self.choose(HAMER=self.hand(.03),HAMER_TEXTURE=hand,WILOR=self.hand(.03)),
                      ('HAMER','WILOR'))

    def test_same_family_marked(self):
        _,scores=p.rank_hands(dict(HAMER=self.hand(),HAMER_TEXTURE=self.hand()),self.loc)
        self.assertFalse(scores['HAMER']['independent_peer'])

    def test_small_margin(self):
        self.assertEqual(self.choose(HAMER=self.hand(),HAMER_TEXTURE=self.hand(.002)),'HAMER_TEXTURE')
    def test_clear_evidence(self):
        self.assertEqual(self.choose(WILOR=self.hand(),HAMER_TEXTURE=self.hand(.10)),'WILOR')
    def test_missing_models(self):
        base={'image':{},'orientation':{'hands':{'R':{'source':'original'}}}}
        with patch.object(hand3d,'readiness',return_value=dict(ready=False,missing=['model'])):
            result,reports,models=p.review_hands(base,None,lambda x:None)
        self.assertEqual(result,base)
        self.assertFalse(reports['R']['adopted'])
        self.assertEqual(len(models),3)
    def test_unverified_review(self):
        data=dict(precision_report=dict(hands={'L':dict(needs_review=True,backend='HAMER')}))
        self.assertTrue(any(r['id']=='precision_L' for r in review_data.issues(data)))


class Profiles(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[1,0,3],[2,0,2],[3,0,1],[1,0,1],[1,.2,0],[1,0,-1],
                         [-1,0,3],[-2,0,2],[-3,0,1],[-1,0,1],[-1,.2,0],[-1,0,-1]],float)
        self.obs=self.p[:,[0,2]]*[.1,-.1]
    def test_scale_invariance(self):
        np.testing.assert_allclose(profile.lengths(self.p),profile.lengths(self.p*50))
    def test_direction_objective(self):
        stylized=self.p.copy()
        stylized[2,0]+=1
        a=profile.settings('ANIME',stylized,self.p,self.obs,np.ones(12))
        b=profile.settings('REALISTIC',stylized,self.p,self.obs,np.ones(12))
        pred=self.obs.copy()
        pred[2,1]+=.03
        self.assertGreater(np.linalg.norm(profile.residual(pred,a)),np.linalg.norm(profile.residual(pred,b)))
        self.assertFalse(profile.validate_projection(pred,self.obs,self.obs,np.ones(12),a))
    def test_preserve_lengths_and_explicit_targets(self):
        for kind in ('ANIME','REALISTIC'):
            obs=self.obs.copy()
            obs[2,1]+=.04
            r=fit.solve(self.p,self.p,obs,np.ones(12),profile=kind)
            self.assertEqual(r['profile'],kind)
            np.testing.assert_allclose(profile.lengths(r['points']),profile.lengths(self.p),atol=1e-8)
            r=fit.solve(self.p,self.p,obs,np.ones(12),camera_only=True,profile=kind)
            np.testing.assert_allclose(r['points'],self.p)
            self.assertFalse(r['pose_accepted'])
