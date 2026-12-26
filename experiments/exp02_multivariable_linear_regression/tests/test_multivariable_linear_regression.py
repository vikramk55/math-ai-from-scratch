import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..multivariable_linear_regression import (
    CASES, TRUE_THETA, analytical_trajectory, curvature, dataset, descent,
    design_matrix, finite_difference, fit_transform, gradient, hessian,
    loss, normal_solution, rank_diagnostic, run, svd_solution,
)


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = dataset("orthogonal")
        self.a = design_matrix(self.x)

    def test_dataset(self):
        self.assertEqual(self.x.shape, (8, 3))
        np.testing.assert_allclose(self.y, self.a @ TRUE_THETA)
        np.testing.assert_allclose(self.x.mean(axis=0), 0)

    def test_feature_correlation(self):
        x, _ = dataset("correlated")
        self.assertAlmostEqual(np.corrcoef(x.T)[0, 2], .95)

    def test_initial_loss(self):
        self.assertAlmostEqual(loss(self.a, self.y, np.zeros(4)), 70.5)

    def test_initial_gradient(self):
        np.testing.assert_allclose(gradient(self.a, self.y, np.zeros(4)), [-3,-4,160,-.1])

    def test_gradient_check_all(self):
        for g,r in CASES:
            x,y=dataset(g)
            a=design_matrix(fit_transform(x,r).apply(x))
            theta=np.array([.3,-.7,.2,1.1])
            np.testing.assert_allclose(gradient(a,y,theta), finite_difference(a,y,theta), atol=1e-6)

    def test_hessian(self):
        np.testing.assert_allclose(hessian(self.a), np.diag([2,2,200,.02]), atol=1e-12)

    def test_raw_condition(self):
        _, k, bound, opt=curvature(self.a)
        self.assertAlmostEqual(k,10000)
        self.assertAlmostEqual(bound,.01)
        self.assertLess(opt,bound)

    def test_standardized_condition(self):
        x,_=dataset("correlated")
        a=design_matrix(fit_transform(x,"standardized").apply(x))
        eig,k,_,_=curvature(a)
        np.testing.assert_allclose(eig,[.1,2,2,3.9])
        self.assertAlmostEqual(k,39)

    def test_whitening(self):
        x,_=dataset("correlated")
        z=fit_transform(x,"whitened").apply(x)
        np.testing.assert_allclose(z.T@z/len(z), np.eye(3), atol=1e-12)

    def test_solvers_original_basis(self):
        for g,r in CASES:
            x,y=dataset(g)
            t=fit_transform(x,r)
            a=design_matrix(t.apply(x))
            for solver in (normal_solution,svd_solution):
                np.testing.assert_allclose(t.raw_parameters(solver(a,y)),TRUE_THETA,atol=1e-8)

    def test_transform_intercept(self):
        x=self.x+np.array([3,4,5])
        t=fit_transform(x,"whitened")
        z=design_matrix(t.apply(x))
        theta=svd_solution(z,design_matrix(x)@TRUE_THETA)
        np.testing.assert_allclose(t.raw_parameters(theta),TRUE_THETA,atol=1e-10)

    def test_one_update(self):
        t=fit_transform(self.x,"standardized")
        a=design_matrix(t.apply(self.x))
        states=descent(a,self.y,.5,1)
        np.testing.assert_allclose(t.raw_parameters(states[-1]),TRUE_THETA)
        self.assertAlmostEqual(loss(a,self.y,states[-1]),0)

    def test_exact_trajectories(self):
        for g,r in CASES:
            x,y=dataset(g)
            a=design_matrix(fit_transform(x,r).apply(x))
            _,_,_,opt=curvature(a)
            np.testing.assert_allclose(descent(a,y,opt,120),analytical_trajectory(a,y,opt,120),atol=1e-8)

    def test_boundary(self):
        x,y=dataset("correlated")
        a=design_matrix(fit_transform(x,"standardized").apply(x))
        _,_,bound,_=curvature(a)
        for factor in [.9,1.,1.05]:
            states=descent(a,y,factor*bound,120)
            end=loss(a,y,states[-1])
            if factor < 1: self.assertLess(end,1e-6)
            elif factor == 1: self.assertGreater(end,6)
            else: self.assertGreater(end,loss(a,y,states[0]))

    def test_rank_deficiency(self):
        a=np.column_stack((self.a,self.a[:,1]))
        with self.assertRaises(ValueError): normal_solution(a,self.y)
        d=rank_diagnostic()
        self.assertEqual(d["rank"],4)
        self.assertEqual(d["columns"],5)
        self.assertLess(d["minimum_norm_loss"],1e-20)
        self.assertLess(d["alternative_loss"],1e-20)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): descent(self.a,self.y,0,1)
        with self.assertRaises(ValueError): descent(self.a,self.y,.1,-1)
        with self.assertRaises(ValueError): fit_transform(np.ones((8,3)),"standardized")
        with self.assertRaises(ValueError): fit_transform(self.x,"unknown")

    def test_zero_updates(self):
        np.testing.assert_allclose(descent(self.a,self.y,.001,0),np.zeros((1,4)))

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            meta=run(out,3)
            self.assertEqual(meta["states"],32)
            self.assertEqual(meta["gradient_checks"],40)
            for name in ("summary.csv","trajectories.csv","hessian_spectrum.png","rank_deficient.json"):
                self.assertGreater((out/name).stat().st_size,0)


if __name__ == "__main__":
    unittest.main()
