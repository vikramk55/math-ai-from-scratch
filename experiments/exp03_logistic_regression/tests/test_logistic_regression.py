"""Independent numerical, analytical, and evidence checks."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..logistic_regression import (
    TRUE_THETA, RIDGE, RUNS, dataset, sigmoid, probabilities, binary_cross_entropy,
    objective, gradient, hessian, smoothness, finite_difference_gradient,
    finite_difference_hessian, descent, newton_reference, separable_ridge_reference,
    metrics, run,
)


class LogisticRegressionTests(unittest.TestCase):
    def setUp(self):
        self.a,self.y=dataset("overlap")
        self.s,self.t=dataset("separable")
        self.zero=np.zeros(3)
        self.probe=np.array([.3,-.7,1.1])

    def test_overlap_dataset(self):
        self.assertEqual(self.a.shape,(24,3))
        self.assertEqual(int(self.y.sum()),12)
        self.assertEqual(np.linalg.matrix_rank(self.a),3)
        for row in np.unique(self.a,axis=0):
            labels=self.y[np.all(self.a==row,axis=1)]
            self.assertEqual(set(labels),{0.,1.})

    def test_separable_dataset(self):
        self.assertEqual(self.s.shape,(4,3))
        np.testing.assert_array_equal(self.t,(self.s[:,2]>0).astype(float))

    def test_sigmoid_values(self):
        np.testing.assert_allclose(sigmoid(np.array([-np.log(3),0.,np.log(3)])),[.25,.5,.75])
        self.assertAlmostEqual(float(sigmoid(0.)),.5)

    def test_stable_extreme_logits(self):
        with np.errstate(over="raise",invalid="raise"):
            p=sigmoid(np.array([-1000.,1000.]))
            np.testing.assert_array_equal(p,[0.,1.])
            a=np.array([[1.,0.,0.],[1.,0.,0.]])
            theta=np.array([1000.,0.,0.])
            self.assertEqual(binary_cross_entropy(a,np.array([1.,0.]),theta),500.)
            self.assertEqual(binary_cross_entropy(a,np.ones(2),theta),0.)
            self.assertTrue(np.isfinite(gradient(a,np.ones(2),theta)).all())

    def test_initial_bce(self):
        self.assertAlmostEqual(binary_cross_entropy(self.a,self.y,self.zero),np.log(2))

    def test_known_probabilities(self):
        np.testing.assert_allclose(sigmoid(np.array([[-1,-1],[-1,1],[1,-1],[1,1]]) @ TRUE_THETA[1:]),
                                   [1/7,3/5,2/5,6/7])

    def test_known_optimum_stationarity(self):
        np.testing.assert_allclose(gradient(self.a,self.y,TRUE_THETA),0,atol=1e-14)

    def test_initial_gradient(self):
        np.testing.assert_allclose(gradient(self.a,self.y,self.zero),[0,-1/6,-1/4])

    def test_first_update(self):
        theta=descent(self.a,self.y,1.,1)[1]
        np.testing.assert_allclose(theta,[0,1/6,1/4])

    def test_gradient_finite_difference(self):
        for a,y in ((self.a,self.y),(self.s,self.t)):
            for ridge in (0.,RIDGE):
                for theta in (self.zero,self.probe):
                    np.testing.assert_allclose(gradient(a,y,theta,ridge),
                        finite_difference_gradient(a,y,theta,ridge),atol=1e-7)

    def test_hessian_finite_difference(self):
        for a,y in ((self.a,self.y),(self.s,self.t)):
            for ridge in (0.,RIDGE):
                np.testing.assert_allclose(hessian(a,self.probe,ridge),
                    finite_difference_hessian(a,y,self.probe,ridge),atol=1e-7)

    def test_hessian_symmetric_positive(self):
        h=hessian(self.a,self.probe)
        np.testing.assert_allclose(h,h.T,atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(h)[0],0)

    def test_curvature_bound(self):
        upper,bound=smoothness(self.a)
        self.assertAlmostEqual(upper,7/24)
        self.assertAlmostEqual(bound,48/7)
        for theta in (self.zero,self.probe,TRUE_THETA,np.array([10.,20.,-30.])):
            self.assertLessEqual(np.linalg.eigvalsh(hessian(self.a,theta))[-1],upper+1e-12)

    def test_intercept_not_regularized(self):
        theta=np.array([3.,2.,-4.])
        self.assertAlmostEqual(objective(self.a,self.y,theta,RIDGE)-objective(self.a,self.y,theta),1.)
        np.testing.assert_allclose(gradient(self.a,self.y,theta,RIDGE)-gradient(self.a,self.y,theta),
                                   [0.,.2,-.4])

    def test_newton_known_reference(self):
        theta,steps=newton_reference(self.a,self.y)
        self.assertLess(steps,20)
        np.testing.assert_allclose(theta,TRUE_THETA,atol=1e-10)

    def test_ridge_reference(self):
        theta,_=newton_reference(self.a,self.y,RIDGE)
        self.assertLess(np.linalg.norm(gradient(self.a,self.y,theta,RIDGE),np.inf),1e-10)
        self.assertLess(np.linalg.norm(theta[1:]),np.linalg.norm(TRUE_THETA[1:]))

    def test_separable_ridge_bisection(self):
        theta,_=newton_reference(self.s,self.t,RIDGE)
        np.testing.assert_allclose(theta,separable_ridge_reference(),atol=1e-10)
        self.assertAlmostEqual(RIDGE*theta[2],float(sigmoid(-theta[2])))

    def test_separable_no_finite_reference(self):
        with self.assertRaises(ValueError):
            newton_reference(self.s,self.t)
        self.assertGreater(binary_cross_entropy(self.s,self.t,np.array([0.,0.,5.])),0.)
        self.assertLess(binary_cross_entropy(self.s,self.t,np.array([0.,0.,10.])),
                        binary_cross_entropy(self.s,self.t,np.array([0.,0.,5.])))

    def test_convergence_to_reference(self):
        theta=descent(self.a,self.y,6.,200)[-1]
        np.testing.assert_allclose(theta,TRUE_THETA,atol=1e-10)

    def test_sufficient_descent(self):
        for spec in RUNS:
            a,y=dataset(spec.geometry)
            if spec.rate<smoothness(a,spec.ridge)[1]:
                losses=[objective(a,y,t,spec.ridge) for t in descent(a,y,spec.rate,200,spec.ridge)]
                self.assertLessEqual(max(np.diff(losses)),1e-12)

    def test_aggressive_rate_counterexample(self):
        states=descent(self.a,self.y,20.,200)
        losses=[objective(self.a,self.y,t) for t in states]
        self.assertGreater(max(np.diff(losses)),.01)
        self.assertGreater(np.mean(losses[-20:])-objective(self.a,self.y,TRUE_THETA),.01)

    def test_separation_weight_growth(self):
        states=descent(self.s,self.t,1.,200)
        self.assertGreater(states[-1,2],states[100,2])
        self.assertGreater(states[-1,2],5.)
        self.assertLess(binary_cross_entropy(self.s,self.t,states[-1]),.01)

    def test_metrics_and_threshold(self):
        p=probabilities(self.a,TRUE_THETA)
        m=metrics(self.y,p)
        self.assertEqual((m["tp"],m["tn"],m["fp"],m["fn"]),(9,9,3,3))
        self.assertAlmostEqual(m["f1"],.75)
        self.assertEqual(metrics(self.y,p,.2)["tp"],11)
        self.assertEqual(metrics(self.y,p,.8)["tp"],6)
        self.assertEqual(metrics(self.y,p,1.)["precision"],0.)

    def test_invalid_and_zero_updates(self):
        np.testing.assert_array_equal(descent(self.a,self.y,1.,0),np.zeros((1,3)))
        for rate,epochs,ridge in [(0.,1,0.),(1.,-1,0.),(1.,1,-1.),(float("nan"),1,0.)]:
            with self.assertRaises(ValueError):
                descent(self.a,self.y,rate,epochs,ridge)
        with self.assertRaises(ValueError): metrics(self.y,probabilities(self.a,self.zero),1.1)
        with self.assertRaises(ValueError): dataset("unknown")

    def test_evidence_files(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            meta=run(out,3)
            self.assertEqual((meta["runs"],meta["states"],meta["gradient_checks"],meta["hessian_checks"]),
                             (7,28,24,72))
            with (out/"trajectories.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))),28)
            for name in ("summary.csv","reference_solutions.csv","threshold_sweep.csv",
                         "predictions.csv","decision_boundaries.png","optimality_verification.png"):
                self.assertGreater((out/name).stat().st_size,0)


if __name__=="__main__":
    unittest.main()
