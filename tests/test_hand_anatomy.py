"""Run pure checks everywhere and numerical tests in the dedicated hand venv."""
import copy
import json
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'screenshot_pose'))
import anatomy_review as ar
import precision


class Guards(unittest.TestCase):
    def setUp(self):
        self.s=SimpleNamespace(hand_anatomy=True,strength=1.,hand_strength=1.)
        self.report={'hands':{'R':{'joints':15}}}
        self.h=dict(native_source='MANO',anatomical_side='R',frame=np.eye(3).tolist(),
                    landmarks=[[0.,0.]]*21,world=[[i,0,0] for i in range(21)],
                    source_rest_palm=np.eye(3).tolist(),bone_frames={})
        self.data=dict(image=dict(width=200,height=300),orientation=dict(hands={'R':self.h}))

    def test_keep_user_edits(self):
        self.assertIn('R',ar.jobs(self.data,self.s,self.report))
        for opts in (dict(hand_anatomy=False),dict(hand_strength=.5),dict(video_batch_updates=True),
                     dict(mirror=True),dict(finger_scope={'thumb'}),dict(hand_reference_r='custom.png'),
                     dict(contact_enabled=True,hand_contact_r='GRIP')):
            s=SimpleNamespace(**dict(vars(self.s),**opts))
            self.assertFalse(ar.jobs(self.data,s,self.report))
        self.h['manual_fingers']=['pinky']
        self.assertFalse(ar.jobs(self.data,self.s,self.report))

    def test_no_hidden_or_partial(self):
        self.assertFalse(ar.jobs(dict(self.data,hidden_arms=['R']),self.s,self.report))
        self.report['hands']['R']['joints']=12
        self.assertFalse(ar.jobs(self.data,self.s,self.report))

    def test_consensus(self):
        job=dict(hand=self.h,peers=[self.h])
        x=np.tile([1.,0.,0.],(3,1))
        y=np.tile([np.cos(.15),np.sin(.15),0],(3,1))
        self.assertTrue(ar.agreement(job,0,y,x))
        self.assertFalse(ar.agreement(job,0,x,y))
        self.assertFalse(ar.agreement(dict(job,peers=[]),0,x,y))

    def test_peer_filter(self):
        pool=dict(A=self.h,B=self.h,C=dict(self.h,frame=np.diag([1,-1,-1]).tolist()),D=self.h)
        scores={k:dict(supported=k!='D') for k in pool}
        self.assertEqual(list(precision.anatomy_peers(self.h,pool,'A',scores)),['B'])


class Solver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import hand_anatomy as ha
        except ImportError:
            raise unittest.SkipTest('requires hand environment')
        path=ROOT/'test_output/v049/control_fists.json'
        if not path.exists():
            raise unittest.SkipTest('requires local MANO observation')
        cls.data=json.loads(path.read_text('utf8'))
        cls.ha=ha
        ha.torch.set_num_threads(1)

    def job(self,side):
        s=SimpleNamespace(hand_anatomy=True,strength=1.,hand_strength=1.)
        report={'hands':{side:dict(joints=15)}}
        return copy.deepcopy(ar.jobs(self.data,s,report)[side])

    def test_hand_lengths_mirror_and_loss(self):
        for side in 'LR':
            job=self.job(side)
            h=job['hand']
            saved=copy.deepcopy(h)
            r=self.ha.solve(job)
            self.assertEqual(saved,h)
            self.assertTrue(r['changes'])
            self.assertLessEqual(r['loss'][1],r['loss'][0]+.0001)
            self.assertLessEqual(r['pixel_error'][1],r['pixel_error'][0]+.001)
            for finger,patch in r['changes'].items():
                i=1+ar.FINGERS.index(finger)*4
                p=np.array(h['world'][i:i+4])
                q=np.vstack((p[0],patch['points']))
                span=lambda pts:np.linalg.norm(np.diff(pts,axis=0),axis=1)
                np.testing.assert_allclose(span(p),span(q),atol=1e-6)
                np.testing.assert_allclose(np.linalg.det(patch['rotations']),1,atol=1e-5)

    def test_ambiguous_and_degenerate(self):
        job=self.job('L')
        job['weights']=[0.]*21
        self.assertEqual(self.ha.solve(job,steps=4)['starts'],3)
        job['hand']['world'][0][0]=float('nan')
        with self.assertRaises(ValueError):
            self.ha.solve(job)
