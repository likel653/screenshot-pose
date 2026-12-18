"""Tests for rest-mesh calibration, joint-chain proposals and fallback."""
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import body_capsules as caps
import limb_mix as mix
import depth_search as ds


class Capsules(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[1,0,2],[2,0,2],[3,0,2],[.45,0,0],[.5,0,-1],[.5,0,-2],
                         [-1,0,2],[-2,0,2],[-3,0,2],[-.45,0,0],[-.5,0,-1],[-.5,0,-2]],float)
        a,b=caps.segments(self.p)
        self.mesh=np.concatenate([x+(y-x)*np.linspace(.25,.75,40)[:,None]+[0,.15,0] for x,y in zip(a,b)])
        self.profile=caps.scan(self.p,self.mesh)

    def test_distances(self):
        a=np.zeros(3);b=np.array([2.,0,0])
        c=np.array([[1,0,-1],[1,1,0],[3,0,0],[4,0,0],[1,0,0]])
        d=np.array([[1,0,1],[2,1,0],[4,0,0],[4,0,0],[1,0,0]])
        np.testing.assert_allclose(caps.distance(a,b,c,d),[0,1,1,2,0])

    def test_scale_and_translation(self):
        p=caps.scan(self.p*20+4,self.mesh*20+4)
        np.testing.assert_allclose(self.profile['radii'],p['radii'])
        np.testing.assert_allclose(p['radii'],[.075]*9)
        np.testing.assert_allclose(caps.collisions(self.p,self.profile),0)

    def test_collision_between_forearms(self):
        p=self.p.copy()
        p[1:3]=[[.5,0,2.5],[-.5,0,3.5]]
        p[7:9]=[[-.5,0,2.5],[.5,0,3.5]]
        values=caps.collisions(np.stack([self.p,p]),self.profile)
        self.assertGreater(values[1,caps.PAIRS.index((1,5))],.1)
        self.assertNotIn((0,1),caps.PAIRS)

    def test_incomplete_scan(self):
        with self.assertRaises(ValueError):caps.scan(self.p,self.mesh[:40])

    def test_rest_intersection_subtracted(self):
        p=self.p.copy()
        p[2]=self.p[8]
        self.profile['rest_overlap']=caps.penetration(p/2,self.profile['radii']).tolist()
        np.testing.assert_allclose(caps.collisions(p,self.profile),0,atol=1e-7)

    def test_filtered_pool(self):
        report=dict(candidates=dict(original={},tight=dict(rejected='identity'),wide=dict(blocked_links=[3]),mirror={}))
        self.assertEqual(list(mix.pack(report,[self.p]*3)),['original'])
        self.assertFalse(mix.pack(report,[self.p]))

    def test_no_double_rotation(self):
        def v(t):
            return np.array([np.cos(t),0,np.sin(t)])
        np.testing.assert_allclose(mix.bounded_direction(v(0),v(.1),v(.15)),v(.15))
        np.testing.assert_allclose(mix.bounded_direction(v(0),v(.1),v(.05)),v(.1))
        np.testing.assert_allclose(mix.bounded_direction(v(3.1),v(-3.1),v(3.12)),v(-3.1))

    def test_256_combinations_keep_ties(self):
        pool={k:ds.directions(self.p) for k in mix.KEYS}
        uv=self.p[:,[0,2]]*[100,-100]+[400,400]
        q,r=mix.choose(self.p,pool,'wide',uv,np.ones(12),(800,800),self.profile)
        self.assertEqual(r['tested'],256)
        self.assertEqual(r['changed'],[])
        np.testing.assert_array_equal(q,self.p)

    def test_bad_directions(self):
        with self.assertRaises(ValueError):
            mix.choose(self.p,dict(original=ds.directions(self.p),wide=np.zeros((8,3))),
                       'original',np.zeros((12,2)),np.ones(12),(800,800),self.profile)

    def test_locked_parts(self):
        desired=self.p.copy()
        desired[2,2]+=.18
        pool={k:ds.directions(desired) for k in mix.KEYS}
        pool['original']=ds.directions(self.p)
        uv=desired[:,[0,2]]*[100,-100]+[400,400]
        _,r=mix.choose(self.p,pool,'original',uv,np.ones(12),(800,800),self.profile,locked=['ARM_L'])
        self.assertNotIn('ARM_L',r['changed'])
        q,r=mix.choose(self.p,pool,'original',uv,np.ones(12),(800,800),self.profile)
        self.assertIn('ARM_L',r['changed'])
        np.testing.assert_allclose(ds.directions(q)[:,1],ds.directions(self.p)[:,1])
        np.testing.assert_array_equal(q[3:],self.p[3:])
