"""Numerical guards for the still-pose beam search."""
import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import render_score as rs


class RenderScore(unittest.TestCase):
    def setUp(self):
        self.base=dict(iou=.72,rms=12.,parts={'ARM_L':.7,'HAND_R':.55},
                       depth=[.12,-.1],palms={'L':1.})
        self.better=dict(self.base,iou=.735,rms=11.)

    def test_tradeoffs(self):
        self.assertTrue(rs.acceptable(self.base,self.better,1200))
        self.assertEqual(rs.guard(dict(self.base,depth=[.00001]),
                                  dict(self.better,depth=[-.00001])),'depth')
        for change,reason in [(dict(rms=12.1),'joints'),(dict(depth=[-.02,-.1]),'depth'),
                              (dict(depth=[.13,-.12]),'depth'),(dict(palms={'L':2.}),'palm'),
                              (dict(parts={'ARM_L':.701,'HAND_R':.54}),'region')]:
            m=dict(self.better,**change)
            self.assertEqual(rs.guard(self.base,m),reason)
            self.assertFalse(rs.acceptable(self.base,m,1200))
        self.assertFalse(rs.acceptable(self.base,dict(self.better,iou=.71),1200))
        partial=dict(self.better,parts={'ARM_L':.6999,'HAND_R':.56})
        self.assertFalse(rs.guard(self.base,partial))
        self.assertFalse(rs.acceptable(self.base,partial,1200))

    def test_local_loss_hidden_by_global_gain(self):
        ref=np.ones((30,30),bool)
        first=ref.copy()
        first[:10]=False
        second=ref.copy()
        second[21:24]=False
        regions={'HAND_L':np.flatnonzero(np.indices(ref.shape)[0]>=20)}
        self.assertGreater(rs.render_math.iou(second,ref),rs.render_math.iou(first,ref))
        self.assertLess(rs.local_iou(second,ref,regions)['HAND_L'],rs.local_iou(first,ref,regions)['HAND_L'])

    def test_order_sign_and_scale(self):
        p=np.zeros((12,3))
        p[[0,6],2]=1
        p[2,1]=-.25
        rule=(2,2,0,12,13,.5,-1)
        for q in (p,p*2+3):
            self.assertAlmostEqual(rs.margins(q,np.eye(3),[rule])[0],.25)
        p[2,1]=.25
        self.assertLess(rs.margins(p,np.eye(3),[rule])[0],0)

    def test_consensus_required(self):
        # Left and right forearms cross at the center.
        uv=np.array([[0,0],[0,10],[10,20],[0,35],[0,45],[0,55],
                     [10,0],[10,10],[0,20],[10,35],[10,45],[10,55]],float)*5
        source=np.column_stack((uv[:,0],np.zeros(12),-uv[:,1]))
        src={'bones':{key:{'pose_head':v} for key,v in zip(rs.ds.NAMES,source)}}
        left=rs.ds.directions(source)
        left[[0,1]]=[0.,-1.,0.]
        right=left.copy()
        right[:,1]*=-1
        pool={'tight':left,'original':left}
        rules=lambda:rs.depth_rules(dict(full_skeleton=src,limb_views=pool),uv,np.ones(12))
        self.assertEqual(rules(),[])
        pool.update(wide=right,context=right)
        self.assertEqual(rules(),[])
        pool['wide']=left
        self.assertTrue(any(a==1 and b==7 and sign==-1 for a,_,_,b,_,_,sign in rules()))

    def test_fallback_without_evidence(self):
        self.assertEqual(rs.depth_rules({},np.zeros((12,2)),np.ones(12)),[])
        self.assertEqual(rs.regions((10,15),np.zeros((12,2)),np.zeros(12),{}),{})
