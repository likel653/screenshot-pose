"""Synthetic camera, occlusion and fallback tests without any model weights."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import image_fit as fit
import depth_search as ds
import review_data


class ImageFitTests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[1,0,3],[2,.2,2],[2,.5,1],[.6,0,1],[.7,-.3,0],[.7,.2,-1],
                         [-1,0,3],[-2,-.1,2],[-2,-.3,1],[-.6,0,1],[-.7,-.3,0],[-.7,.2,-1]])
        self.uv=self.p[:,[0,2]]*[60,-60]+[200,230]
        self.views=np.stack([self.p]*4)
        self.weights=np.ones(12)
        self.rgb=np.zeros((400,400,3),np.uint8)
        self.rgb[40:300,70:330]=180

    def test_camera_orthographic(self):
        c=fit.camera(self.p,self.uv,self.weights,np.array([200,200]))
        np.testing.assert_allclose(fit.project(self.p,c),self.uv,atol=1e-7)
        self.assertEqual(c[3],0)

    def test_perspective_is_about_principal_point(self):
        c=np.zeros(3),100,np.array([10,0]),.1,np.array([320,240])
        x=fit.project(np.array([[1,0,0],[1,1,0]],float),c)
        np.testing.assert_allclose(x,[[430,240],[420,240]])

    def test_hidden_joint(self):
        self.uv[2]=self.uv[[7,8]].mean(0)
        hidden,uncertain,orders=fit.overlaps(self.uv,self.views,240)
        self.assertIn(2,hidden)
        self.views[:2,2,1]=-2
        hidden,uncertain,_=fit.overlaps(self.uv,self.views,240)
        self.assertIn(2,uncertain)
        self.assertNotIn(2,hidden)

    def test_crossing_away_from_endpoints(self):
        self.uv[[1,2,7,8]]=[[60,60],[140,140],[60,140],[140,60]]
        order=fit.crossings(self.uv,self.views)
        self.assertIn((1,7,.5,.5,1),order)
        self.views[0:2,[1,2],1]=-1
        self.assertIn((1,7,.5,.5,0),fit.crossings(self.uv,self.views))

    def test_no_background_or_identity(self):
        q,a=fit.fit(self.p,self.views,self.uv,self.weights,self.rgb*0)
        self.assertEqual(a['reason'],'unverified_mask')
        np.testing.assert_array_equal(q,self.p)

    def test_unnecessary_edit_rejected(self):
        q,a=fit.fit(self.p,self.views,self.uv,self.weights,self.rgb)
        self.assertEqual(a['reason'],'keep')
        np.testing.assert_array_equal(q,self.p)

    def test_no_depth_or_length_drift(self):
        for v in ds.directions(self.p):
            trial=fit.alternatives(v,1.5)
            np.testing.assert_allclose(ds.norm(trial),1)
            np.testing.assert_allclose(trial[:,1],v[1])

    def test_missing_anchors(self):
        self.weights[0]=0
        _,a=fit.fit(self.p,self.views,self.uv,self.weights,self.rgb)
        self.assertEqual(a['reason'],'insufficient_anchors')

    def test_review_matches_anatomical_side(self):
        data={'precision_body':{'image_fit':{'uncertain':[7,8,4]}}}
        keys=[r['id'] for r in review_data.issues(data)]
        self.assertEqual(keys.count('overlap_ARM_R'),1)
        self.assertIn('overlap_LEG_L',keys)
