import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
from render_math import raster, iou, improves


class RenderMath(unittest.TestCase):
    def test_union_clipping_and_shared_edges(self):
        corners=np.array([[-2,1],[4,1],[4,8],[-2,8]],float)
        indices=np.array([[0,1,2],[0,2,3],[2,1,0],[1,1,1]])
        expected=np.zeros((6,6),bool)
        expected[1:,:4]=True
        actual=raster(corners,indices,expected.shape)
        np.testing.assert_array_equal(expected,actual)
        self.assertEqual(iou(actual,expected),1.)

    def test_matches_pixel_centers(self):
        rng=np.random.default_rng(9)
        y,x=np.indices((31,28))+.5
        for _ in range(60):
            tri=rng.uniform(-15,45,size=(3,2))
            edges=np.roll(tri,-1,axis=0)-tri
            signed=np.stack([(x-a[0])*b[1]-(y-a[1])*b[0] for a,b in zip(tri,edges)])
            expected=(signed>0).all(0)|(signed<0).all(0)
            actual=raster(tri,np.array([[0,1,2]]),expected.shape)
            np.testing.assert_array_equal(actual,expected)

    def test_joint_regression_rejected(self):
        self.assertFalse(improves((.6,10),(.7,11)))
        self.assertFalse(improves((.6,10),(.599,9)))
        self.assertTrue(improves((.6,10),(.605,9.9)))
