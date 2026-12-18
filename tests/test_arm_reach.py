import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import reach_math as rm
import camera_data


class TestReach(unittest.TestCase):
    def setUp(self):
        self.p=np.zeros((12,3))
        self.p[:3]=[[1,0,2],[1,-.5,2],[1,-1,2]]
        self.p[6:9]=self.p[:3]*[-1,1,1]
        self.c=dict(pivot=np.array([.6,0,2]),points=[0],children=[],limit=np.radians(12),torso=False)
        self.goal=np.array([1,-1.03,2])
        self.cam=dict(rotation=np.eye(3),shift=[.5,.4],scale=.2)

    def test_reachable(self):
        self.assertIsNone(rm.propose(self.p,[self.c],{'L':[1,-.9,2]}))
        self.assertIsNone(rm.propose(self.p,[],{'L':self.goal}))

    def test_clavicle_first_and_scale(self):
        trunk=dict(self.c,torso=True,limit=np.radians(3),children=[1],points=[0,6])
        plan=rm.propose(self.p,[trunk,self.c],{'L':self.goal})
        self.assertEqual(plan['stage'],'clavicle')
        self.assertLess(plan['remaining'],.002)
        np.testing.assert_equal(plan['rotations'][0],0.)
        scaled=rm.propose(self.p*100,[dict(self.c,pivot=self.c['pivot']*100)],{'L':self.goal*100})
        np.testing.assert_allclose(plan['rotations'][1],scaled['rotations'][0],atol=1e-6)

    def test_dual_limit(self):
        controls=[self.c,dict(self.c,pivot=[-.6,0,2],points=[6])]
        plan=rm.propose(self.p,controls,{'L':[1,-1.3,2],'R':[-1,-1.3,2]})
        self.assertLess(plan['remaining'],.5)
        self.assertTrue(np.all(np.linalg.norm(plan['rotations'],axis=1)<=np.radians(12)+1e-8))

    def test_image_confidence(self):
        p=self.p[:,[0,2,1]]
        uv=camera_data.project(p,self.cam)
        uv[2,1]+=.01
        weights=np.ones(12)
        self.assertIn('L',rm.image_goals(p,uv,weights,self.cam))
        weights[1]=.4
        self.assertFalse(rm.image_goals(p,uv,weights,self.cam))
        uv[2,1]+=.1
        self.assertFalse(rm.image_goals(p,uv,np.ones(12),self.cam))

    def test_perspective(self):
        cam=dict(self.cam,type='PERSPECTIVE',translation=[0,4,0],normalized_intrinsics=[1,1,.5,.5])
        uv=camera_data.project(self.p,cam)[2]
        wrist,distance=rm.project_to_ray(self.p[0],self.p[2],uv,cam)
        np.testing.assert_allclose(wrist,self.p[2])
        self.assertLessEqual(distance,1.)
        with self.assertRaises(ValueError):
            rm.project_to_ray(self.p[0],self.p[2],uv,dict(cam,translation=[0,-4,0]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            rm.propose(self.p,[self.c],{'L':[0,np.nan,1]})
