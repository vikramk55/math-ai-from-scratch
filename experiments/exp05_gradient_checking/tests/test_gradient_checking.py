"""Automated checks for numerical differentiation, auditing and edge cases."""
import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.exp05_gradient_checking import gradient_checking as m


class GradientCheckingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.objects = m.objectives()
        cls.scalar = m.scalar_sweep()
        cls.sweep, cls.checks, cls.audits, cls.directions = m.model_audit(cls.objects)

    def sample(self, method, h, precision="float64", function="exponential"):
        return m.scalar_sample(function, precision, method, h)

    def test_scalar_sweep_count(self):
        self.assertEqual(len(self.scalar), 204)

    def test_forward_formula(self):
        self.assertAlmostEqual(self.sample("forward",.1)["estimate"],(math.exp(.8)-math.exp(.7))/.1)

    def test_central_formula(self):
        self.assertAlmostEqual(self.sample("central",.1)["estimate"],(math.exp(.8)-math.exp(.6))/.2)

    def test_richardson_formula(self):
        a,b=self.sample("central",.1)["estimate"],self.sample("central",.05)["estimate"]
        self.assertAlmostEqual(self.sample("richardson",.1)["estimate"],(4*b-a)/3)

    def test_forward_order(self):
        error=lambda h:self.sample("forward",h)["abs_error"]
        self.assertTrue(9 < error(.1)/error(.01) < 11)

    def test_central_order(self):
        error=lambda h:self.sample("central",h)["abs_error"]
        self.assertTrue(95 < error(.1)/error(.01) < 105)

    def test_richardson_order(self):
        error=lambda h:self.sample("richardson",h)["abs_error"]
        self.assertTrue(9000 < error(.1)/error(.01) < 11000)

    def test_quadratic_exact_in_real_arithmetic(self):
        self.assertLess(self.sample("central",.1,function="quadratic")["abs_error"],1e-14)

    def test_float32_step_collapse(self):
        result=self.sample("central",1e-9,"float32")
        self.assertFalse(result["valid"])
        self.assertIsNone(result["estimate"])

    def test_float64_richardson_step_collapse(self):
        self.assertFalse(self.sample("richardson",1e-16)["valid"])

    def test_smaller_step_can_be_worse(self):
        self.assertGreater(self.sample("central",1e-15)["abs_error"],self.sample("central",1e-5)["abs_error"])

    def test_encoded_float32_reference(self):
        self.assertEqual(self.sample("forward",.01,"float32")["reference"],math.exp(float(np.float32(.7))))

    def test_invalid_scalar_config(self):
        for args in (("bad","float64","central",.1),("exponential","bad","central",.1),
                     ("exponential","float64","bad",.1),("exponential","float64","central",0)):
            with self.assertRaises(ValueError):
                m.scalar_sample(*args)

    def test_objective_dimensions(self):
        self.assertEqual([len(o.labels) for o in self.objects],[2,4,3,17,17])
        self.assertEqual(len(self.objects),5)

    def test_probe_is_copy(self):
        p=self.objects[0].probe(0)
        p[0]=99
        self.assertNotEqual(self.objects[0].probe(0)[0],99)

    def test_independent_finite_difference(self):
        t=np.array([.3,-.8]); snapshot=t.copy()
        g=m.finite_difference(lambda z:float(z[0]**2+3*z[0]*z[1]+2*z[1]**2),t)
        np.testing.assert_allclose(g,[2*t[0]+3*t[1],3*t[0]+4*t[1]],atol=1e-9)
        np.testing.assert_array_equal(t,snapshot)

    def test_finite_difference_evaluation_count(self):
        calls=[]
        m.finite_difference(lambda z:calls.append(z.copy()) or float(z@z),np.ones(4))
        self.assertEqual(len(calls),8)

    def test_collapsed_multivariable_step(self):
        with self.assertRaises(ValueError):
            m.finite_difference(lambda t:float(t@t),np.array([1.]),1e-20)

    def test_validation_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            m.finite_difference(lambda z:float(z@z),[np.nan])
        with self.assertRaises(FloatingPointError):
            m.finite_difference(lambda z:float("inf"),[0.])

    def test_all_correct_audits(self):
        good=[r for r in self.audits if r["fault"]=="correct"]
        self.assertEqual(len(good),10)
        self.assertTrue(all(r["passed"] for r in good))

    def test_all_injected_faults_detected(self):
        bad=[r for r in self.audits if r["fault"]!="correct"]
        self.assertEqual(len(bad),30)
        self.assertTrue(all(not r["passed"] for r in bad))

    def test_coordinate_counts(self):
        self.assertEqual(len(self.checks),344)
        self.assertEqual(sum(r["fault"]=="correct" for r in self.checks),86)

    def test_model_sweep_counts(self):
        self.assertEqual(len(self.sweep),80)

    def test_faults_do_not_mutate_exact(self):
        g=np.array([1.,-4.,2.]);original=g.copy()
        np.testing.assert_array_equal(m.candidate_gradient(g,"sign_flip",4),[1,4,2])
        np.testing.assert_array_equal(m.candidate_gradient(g,"zero_component",4),[1,0,2])
        np.testing.assert_array_equal(m.candidate_gradient(g,"scale_mismatch",4),[4,-16,8])
        np.testing.assert_array_equal(g,original)

    def test_mixed_tolerance_near_zero(self):
        d,t,r=m.error_metrics([0.,1.],[1e-9,1.000001])
        self.assertTrue(np.all(r<=1))
        self.assertGreater(t[0],m.ATOL)

    def test_error_metrics_shape_and_values(self):
        for a,n in (([1],[1,2]),([np.inf],[1]),([],[])):
            with self.assertRaises(ValueError):
                m.error_metrics(a,n)

    def test_direction_unit_norms(self):
        self.assertTrue(all(abs(np.linalg.norm(v)-1)<1e-12 for _,v in m.direction_set(17)))

    def test_directional_eval_count(self):
        calls=[]
        t=np.array([1.,2.]);v=np.array([1.,0.])
        d=m.directional_difference(lambda z:calls.append(z.copy()) or float(z@z),t,v)
        self.assertAlmostEqual(d,2.)
        self.assertEqual(len(calls),2)

    def test_correct_directions(self):
        good=[r for r in self.directions if r["fault"]=="correct"]
        self.assertEqual(len(good),30)
        self.assertTrue(all(r["passed"] for r in good))
        self.assertEqual(len(self.directions),120)

    def test_kink_false_reassurance(self):
        edge=m.edge_cases()["kink"]
        self.assertEqual((edge["forward"],edge["backward"],edge["central"]),(1.,-1.,0.))
        self.assertFalse(edge["differentiable"])

    def test_direction_blind_spot(self):
        edge=m.edge_cases()["directional_blind_spot"]
        self.assertFalse(edge["coordinate_pass"])
        self.assertTrue(edge["direction_pass"])

    def test_descent_and_ascent(self):
        rows=m.descent_study()
        self.assertEqual(len(rows),8)
        self.assertTrue(all(r["actual_change"]<0 if r["direction"]=="descent" else r["actual_change"]>0 for r in rows))

    def test_descent_remainder_order(self):
        rows=m.descent_study()[:4]
        for a,b in zip(rows,rows[1:]):
            self.assertTrue(95<a["remainder"]/b["remainder"]<105)

    def test_generated_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta=m.run_experiment(tmp)
            self.assertTrue(meta["verification_passed"])
            self.assertEqual(meta["detected_faulty_audits"],30)
            with (Path(tmp)/"coordinate_checks.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),344)


if __name__=="__main__":
    unittest.main()
