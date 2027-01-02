"""Numerical and contract tests for the sixth experiment."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.exp06_svd_and_dimensionality_reduction import svd_and_dimensionality_reduction as ex


class TestSVD(unittest.TestCase):
    def setUp(self):
        self.a = ex.matrix_case()
        self.u, self.s, self.vt = ex.thin_svd(self.a)

    def test_known_spectrum(self):
        np.testing.assert_allclose(self.s, [6,3,1], atol=1e-12)

    def test_thin_shapes(self):
        self.assertEqual((self.u.shape,self.s.shape,self.vt.shape),((4,3),(3,),(3,3)))

    def test_reconstruction(self):
        np.testing.assert_allclose(ex.truncate(self.u,self.s,self.vt,3),self.a,atol=1e-12)

    def test_left_orthogonality(self):
        np.testing.assert_allclose(self.u.T@self.u,np.eye(3),atol=1e-12)

    def test_right_orthogonality(self):
        np.testing.assert_allclose(self.vt@self.vt.T,np.eye(3),atol=1e-12)

    def test_frobenius_energy(self):
        self.assertAlmostEqual(np.sum(self.a**2),46)

    def test_gram_spectrum(self):
        np.testing.assert_allclose(np.linalg.eigvalsh(self.a.T@self.a),[1,9,36])

    def test_rank_zero(self):
        np.testing.assert_array_equal(ex.truncate(self.u,self.s,self.vt,0),np.zeros_like(self.a))

    def test_rank_one(self):
        self.assertEqual(np.linalg.matrix_rank(ex.truncate(self.u,self.s,self.vt,1)),1)

    def test_rank_errors(self):
        for k,expected in enumerate([np.sqrt(46),np.sqrt(10),1,0]):
            self.assertAlmostEqual(ex.rank_metrics(self.a,self.u,self.s,self.vt,k)["frobenius_error"],expected)

    def test_spectral_errors(self):
        for k,expected in enumerate([6,3,1,0]):
            self.assertAlmostEqual(ex.rank_metrics(self.a,self.u,self.s,self.vt,k)["spectral_error"],expected)

    def test_feasible_baseline(self):
        for k in range(4):
            m=ex.rank_metrics(self.a,self.u,self.s,self.vt,k)
            self.assertLessEqual(m["frobenius_error"],m["baseline_error"]+1e-12)

    def test_rank_deficient(self):
        a=ex.matrix_case((6,3,0))
        u,s,vt=ex.thin_svd(a)
        self.assertEqual(np.linalg.matrix_rank(a),2)
        np.testing.assert_allclose(ex.truncate(u,s,vt,2),a,atol=1e-12)

    def test_repeated_subspace(self):
        a=ex.matrix_case((6,3,3))
        u,s,vt=ex.thin_svd(a)
        rotation=np.array([[0,-1],[1,0]])
        v=vt.copy()
        v[1:]=rotation@v[1:]
        np.testing.assert_allclose(v[1:].T@v[1:],vt[1:].T@vt[1:],atol=1e-12)
        np.testing.assert_allclose((u[:,1:]@rotation.T*s[1:])@v[1:],(u[:,1:]*s[1:])@vt[1:],atol=1e-12)

    def test_wide_matrix(self):
        u,s,vt=ex.thin_svd(self.a.T)
        np.testing.assert_allclose(ex.truncate(u,s,vt,3),self.a.T,atol=1e-12)

    def test_zero_energy(self):
        a=np.zeros((3,2))
        self.assertIsNone(ex.rank_metrics(a,*ex.thin_svd(a),0)["retained_energy"])

    def test_invalid_rank(self):
        for k in [-1,4,1.5]:
            with self.assertRaises(ValueError):
                ex.truncate(self.u,self.s,self.vt,k)

    def test_invalid_input(self):
        for a in [[],[1,2],[[np.inf]],np.empty((3,0))]:
            with self.assertRaises(ValueError):
                ex.thin_svd(a)


class TestPCA(unittest.TestCase):
    def setUp(self):
        self.x,self.scaled=ex.pca_data()
        self.model=ex.fit_pca(self.x)

    def test_centering(self):
        np.testing.assert_allclose(self.model["z"].mean(0),0,atol=1e-12)

    def test_mean(self):
        np.testing.assert_allclose(self.model["mean"],[10,-4,2])

    def test_known_variance(self):
        np.testing.assert_allclose(self.model["variance"],8*np.array([16,4,.25])/7)

    def test_covariance_reference(self):
        np.testing.assert_allclose(ex.covariance_reference(self.model["z"])[0],self.model["variance"])

    def test_explained_variance(self):
        np.testing.assert_allclose(self.model["ratio"],[64/81,16/81,1/81])

    def test_scores_covariance(self):
        t=ex.transform(self.x,self.model,3)
        np.testing.assert_allclose(t.T@t/7,np.diag(self.model["variance"]),atol=1e-12)

    def test_rank_zero_mean(self):
        np.testing.assert_allclose(ex.inverse_transform(ex.transform(self.x,self.model,0),self.model),np.tile(self.model["mean"],(8,1)))

    def test_full_inverse(self):
        np.testing.assert_allclose(ex.inverse_transform(ex.transform(self.x,self.model,3),self.model),self.x,atol=1e-12)

    def test_rank_two_tail(self):
        err=np.linalg.norm(self.x-ex.inverse_transform(ex.transform(self.x,self.model,2),self.model))
        self.assertAlmostEqual(err,np.sqrt(2))

    def test_standardized_variance(self):
        model=ex.fit_pca(self.scaled,True)
        np.testing.assert_allclose(model["z"].std(0),1)

    def test_scaling_changes_objective(self):
        raw=ex.fit_pca(self.scaled)
        std=ex.fit_pca(self.scaled,True)
        self.assertGreater(raw["ratio"][0],.99)
        self.assertLess(std["ratio"][0],.65)

    def test_constant_feature(self):
        with self.assertRaises(ValueError):
            ex.fit_pca(np.ones((4,3)),True)

    def test_small_sample(self):
        with self.assertRaises(ValueError):
            ex.fit_pca([[1,2,3]])

    def test_holdout_no_refit(self):
        model=ex.fit_pca(self.scaled,True)
        mean=model["mean"].copy()
        holdout=np.array([[24.,3.4,1.07],[13.,2.3,.91]])
        scores=ex.transform(holdout,model,3)
        np.testing.assert_array_equal(model["mean"],mean)
        np.testing.assert_allclose(ex.inverse_transform(scores,model),holdout,atol=1e-12)

    def test_feature_mismatch(self):
        with self.assertRaises(ValueError):
            ex.transform([[1,2]],self.model,2)

    def test_zero_variance_raw(self):
        np.testing.assert_array_equal(ex.fit_pca(np.ones((4,3)))["ratio"],[0,0,0])


class TestImageAndEvidence(unittest.TestCase):
    def test_image_shape_and_range(self):
        a=ex.synthetic_image()
        self.assertEqual(a.shape,(32,40))
        self.assertTrue(np.all((a>=0)&(a<=1)))

    def test_image_storage(self):
        a=ex.synthetic_image()
        u,s,vt=ex.thin_svd(a)
        self.assertEqual(ex.rank_metrics(a,u,s,vt,4)["factor_values"],292)
        self.assertLess(ex.rank_metrics(a,u,s,vt,24)["compression_ratio"],1)

    def test_image_monotonic(self):
        a=ex.synthetic_image()
        u,s,vt=ex.thin_svd(a)
        errors=[ex.rank_metrics(a,u,s,vt,k)["frobenius_error"] for k in ex.IMAGE_RANKS]
        self.assertTrue(np.all(np.diff(errors)<=1e-12))

    def test_output_contract(self):
        with tempfile.TemporaryDirectory() as d:
            m=ex.run(d)
            self.assertEqual((m["matrix_rank_rows"],m["pca_rank_rows"],m["checks_passed"]),(20,12,115))
            with (Path(d)/"verification.csv").open() as f:
                self.assertTrue(all(r["passed"]=="True" for r in csv.DictReader(f)))
            self.assertTrue(json.loads((Path(d)/"edge_cases.json").read_text())["heldout_uses_training_fit"])


if __name__=="__main__":
    unittest.main()
