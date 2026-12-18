"""Geometry and fallback checks for still-image depth refinement."""
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import depth_search as ds
import pose_data


class DepthSearch(unittest.TestCase):
    def setUp(self):
        self.doc=pose_data.template_pose()
        self.doc.update(reference_2d_source='rtmw_384x288',depth_source='rtmw3d_relative_depth')
        self.doc['world_landmarks'][13]['z']=.25
        self.doc['world_landmarks'][15]['z']=.55
        self.doc['body_candidates']=[dict(source=self.doc['depth_source'],world_landmarks=self.doc['world_landmarks'])]
        self.p=ds.world_points(self.doc)
        self.uv=self.p[:,[0,2]]*[500,-500]
        self.views=[self.p,self.p*[1,-1,1],self.p*[1,-1,1],self.p*[1,-1,1]]

    def test_lengths_and_non_increasing_penalty(self):
        q,rows=ds.search(self.p,self.views,self.uv,np.ones(12))
        self.assertTrue(rows['ARM_L']['applied'])
        self.assertGreater(rows['ARM_L']['tested'],3000)
        for row in rows.values():
            if row['applied']:
                self.assertLessEqual(row['reprojection'][1],row['reprojection'][0]+.01)
                self.assertLessEqual(row['bend_after'],160)
        a=ds.START
        np.testing.assert_allclose(ds.norm(q[a+1]-q[a]),ds.norm(self.p[a+1]-self.p[a]))
        np.testing.assert_array_equal(q[::3],self.p[::3])

    def test_low_visibility(self):
        q,rows=ds.search(self.p,self.views,self.uv,np.zeros(12))
        np.testing.assert_array_equal(q,self.p)
        self.assertTrue(all(r['reason']=='weak_projection' for r in rows.values()))

    def test_degenerate_projection(self):
        self.p[1]=self.p[0]+[0,.2,0]
        q,rows=ds.search(self.p,self.views,self.uv,np.ones(12))
        np.testing.assert_array_equal(q[:3],self.p[:3])
        self.assertEqual(rows['ARM_L']['reason'],'ambiguous_axis')

    def test_no_false_consensus_on_singleton(self):
        self.assertIs(ds.refine(self.doc,[self.p],native=False),self.doc)
        self.doc['edited_indices']=[13]
        self.assertIs(ds.refine(self.doc,self.views,native=False),self.doc)

    def test_finite_only(self):
        self.views[-1][1,2]=np.nan
        with self.assertRaises(ValueError):
            ds.search(self.p,self.views,self.uv,np.ones(12))

    def test_original_is_recoverable(self):
        saved=copy.deepcopy(self.doc)
        doc=ds.refine(self.doc,self.views,native=False)
        self.assertEqual(self.doc,saved)
        self.assertTrue(doc['precision_body']['depth_search']['applied'])
        self.assertEqual(doc['body_candidates'][-1]['world_landmarks'],saved['world_landmarks'])
        self.assertTrue(doc['body_candidates'][-1]['manual_only'])
        self.assertEqual(doc['world_landmarks'],doc['body_candidates'][0]['world_landmarks'])
        pose_data.validate(json.loads(json.dumps(doc,allow_nan=False)))
        for k in (17,19,21):
            for axis in 'xyz':
                def delta(d):
                    return d['world_landmarks'][k][axis]-d['world_landmarks'][15][axis]
                self.assertAlmostEqual(delta(doc),delta(saved))

    def test_rigid_subtrees_preserve_wrist_roll(self):
        q,rows=ds.search(self.p,self.views,self.uv,np.ones(12))
        bones={}
        for i,n in enumerate(ds.NAMES):
            bones[n]=dict(parent=ds.NAMES[i-1] if i%3 else None,pose_head=self.p[i],
                          pose_tail=self.p[i+1] if i%3!=2 else self.p[i]+[0,.1,0],pose_rotation=np.eye(3))
        bones['l_wrist_twist']=dict(bones['l_wrist'],parent='l_lowarm')
        bones['l_wrist']['parent']='l_wrist_twist'
        ds.move_skeleton(dict(bones=bones),self.p,q)
        np.testing.assert_allclose([bones[n]['pose_head'] for n in ds.NAMES],q,atol=1e-8)
        np.testing.assert_allclose(bones['l_wrist_twist']['pose_head'],q[2],atol=1e-8)
        np.testing.assert_allclose(bones['l_wrist']['pose_rotation'],np.eye(3))
        for i in ds.START:
            b=bones[ds.NAMES[i]]
            np.testing.assert_allclose(b['pose_tail'],q[i+1],atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(b['pose_rotation']),1.)

    def test_mirror_swaps_limbs_and_flips_horizontal(self):
        raw={'joints':np.arange(36).reshape(1,12,3)}
        xyz=ds.sam_view(raw,ds.NAMES)
        mirror=ds.sam_view(raw,ds.NAMES,True)
        np.testing.assert_array_equal(mirror[:6],xyz[6:]*[-1,1,1])
