"""CPU-only checks for the experimental P0/P1 workflow."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/pose_lab'))
from ranking import spin, CHAINS, A, B, grouped_predictions, subject_mask, hypotheses


class PoseLabTests(unittest.TestCase):
    def test_endpoints_and_lengths(self):
        p=np.random.default_rng(44).normal(size=(12,3))
        for chain in CHAINS:
            q=spin(p,chain,25)
            np.testing.assert_allclose(np.delete(q,chain[1],0),np.delete(p,chain[1],0))
            np.testing.assert_allclose(np.linalg.norm(q[B]-q[A],axis=1),np.linalg.norm(p[B]-p[A],axis=1))
            np.testing.assert_allclose(spin(q,chain,-25),p,atol=1e-10)

    def test_straight_limb(self):
        p=np.zeros((12,3))
        np.testing.assert_array_equal(spin(p,CHAINS[0],25),p)

    def test_unseen_family_labels_cannot_influence_score(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(9,4,6))
        y=rng.normal(size=(9,4))
        families=list('aaabbbccc')
        scores,folds=grouped_predictions(x,y,families)
        for group,fold in folds.items():
            self.assertNotIn(group,fold['train'])
        y[:3]*=-100
        modified,_=grouped_predictions(x,y,families)
        np.testing.assert_allclose(scores[:3],modified[:3])

    def test_no_single_group(self):
        with self.assertRaises(ValueError):
            grouped_predictions(np.zeros((3,4,6)),np.zeros((3,4)),['same']*3)

    def test_flat_background(self):
        im=np.zeros((32,32,3),np.uint8)
        im[6:23,7:15]=120
        np.testing.assert_array_equal(subject_mask(im),im[:,:,0]>0)

    def test_hypotheses(self):
        xyz=np.arange(36).reshape(12,3).tolist()
        uv=np.arange(24).reshape(12,2).tolist()
        doc=dict(candidates={k:dict(xyz=xyz,uv=uv) for k in ('base','tight','wide','mirror')})
        result=hypotheses(doc)
        self.assertEqual(len(result),12)
        np.testing.assert_array_equal(result['base'][0],xyz)
