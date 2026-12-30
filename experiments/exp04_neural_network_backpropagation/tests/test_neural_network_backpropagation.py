"""Unit and integration tests for Experiment 04."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from experiments.exp04_neural_network_backpropagation import neural_network_backpropagation as m


class BackpropagationTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = m.dataset("xor")
        self.theta = m.initialize()

    def test_xor_labels(self):
        np.testing.assert_array_equal(self.y.ravel(), [0,1,1,0])

    def test_linear_labels(self):
        np.testing.assert_array_equal(m.dataset("linear")[1].ravel(), [0,0,1,1])

    def test_parameter_shapes(self):
        self.assertEqual(tuple(a.shape for a in self.theta.arrays()), m.SHAPES)
        self.assertEqual(len(self.theta.flat()), 17)

    def test_flat_roundtrip(self):
        np.testing.assert_array_equal(m.Parameters.from_flat(self.theta.flat()).flat(), self.theta.flat())

    def test_forward_shapes(self):
        f = m.forward(self.x, self.theta)
        self.assertEqual((f.z1.shape, f.h.shape, f.z2.shape, f.p.shape), ((4,4),(4,4),(4,1),(4,1)))

    def test_sigmoid_extremes(self):
        np.testing.assert_allclose(m.sigmoid([-1000,0,1000]), [0,.5,1])

    def test_logit_loss_extremes(self):
        self.assertEqual(m.loss_from_logits(np.array([1000.,-1000.]), np.array([0.,1.])), 1000.)
        self.assertEqual(m.loss_from_logits(np.array([1000.,-1000.]), np.array([1.,0.])), 0.)

    def test_loss_at_zero(self):
        self.assertAlmostEqual(m.loss(self.x,self.y,m.initialize("zero")), np.log(2))

    def test_activation_derivatives(self):
        z = np.array([-2.,-.4,0.,.7,2.])
        for kind in m.ACTIVATIONS:
            with self.subTest(kind=kind):
                np.testing.assert_allclose(m.activation_derivative(z,kind),
                    (m.activate(z+1e-5,kind)-m.activate(z-1e-5,kind))/2e-5, atol=1e-9)

    def test_saturated_derivatives_nonnegative(self):
        for kind in ("tanh","sigmoid"):
            d = m.activation_derivative(np.array([-100.,100.]),kind)
            self.assertTrue(np.all(d > 0) and np.all(d < 1e-40))

    def test_gradient_shapes(self):
        self.assertEqual(tuple(a.shape for a in m.gradients(self.x,self.y,self.theta).arrays()), m.SHAPES)

    def test_scalar_forward_all_probes(self):
        _, rows = m.verification()
        self.assertEqual(len(rows),12)
        self.assertTrue(all(r["passed"] for r in rows))

    def test_all_gradient_components(self):
        rows, _ = m.verification()
        self.assertEqual(len(rows),204)
        self.assertTrue(all(r["passed"] for r in rows))

    def test_bias_broadcast_reduction(self):
        f = m.forward(self.x,self.theta)
        g = m.gradients(self.x,self.y,self.theta)
        self.assertAlmostEqual(g.b2.item(), float((f.p-self.y).mean()))

    def test_simultaneous_update(self):
        before = self.theta.flat().copy()
        g = m.gradients(self.x,self.y,self.theta)
        np.testing.assert_allclose(m.update(self.theta,g,.1).flat(),before-.1*g.flat())
        np.testing.assert_array_equal(self.theta.flat(),before)

    def test_first_step_improves_loss(self):
        next_theta = m.update(self.theta,m.gradients(self.x,self.y,self.theta),1)
        self.assertLess(m.loss(self.x,self.y,next_theta),m.loss(self.x,self.y,self.theta))

    def test_zero_initialization_stationary(self):
        np.testing.assert_array_equal(m.gradients(self.x,self.y,m.initialize("zero")).flat(),np.zeros(17))

    def test_identity_collapses_to_affine(self):
        t = self.theta
        expected = self.x @ (t.W1 @ t.W2) + t.b1 @ t.W2 + t.b2
        np.testing.assert_allclose(m.forward(self.x,t,"identity").z2,expected,atol=1e-15)

    def test_constructive_xor(self):
        f = m.forward(self.x,m.constructive_xor())
        np.testing.assert_array_equal(m.prediction(f),self.y)

    def test_tanh_learns_xor(self):
        rows,_ = m.train("xor","tanh","fixed",1)
        self.assertEqual(rows[-1]["accuracy"],1)
        self.assertLess(rows[-1]["loss"],.003)

    def test_sigmoid_learns_xor(self):
        rows,_ = m.train("xor","sigmoid","fixed",1)
        self.assertEqual(rows[-1]["accuracy"],1)
        self.assertLess(rows[-1]["loss"],.02)

    def test_identity_xor_loss_floor(self):
        rows,_ = m.train("xor","identity","fixed",1)
        self.assertAlmostEqual(rows[-1]["loss"],np.log(2),places=10)
        self.assertLess(rows[-1]["accuracy"],1)

    def test_identity_linear_control(self):
        rows,_ = m.train("linear","identity","fixed",1)
        self.assertEqual(rows[-1]["accuracy"],1)
        self.assertLess(rows[-1]["loss"],.001)

    def test_saturation_reduces_initial_derivative(self):
        f = m.forward(self.x,self.theta)
        s = m.forward(self.x,m.initialize("saturated"))
        self.assertLess(m.activation_derivative(s.z1,"tanh").mean(),
                        m.activation_derivative(f.z1,"tanh").mean()/10)

    def test_invalid_inputs(self):
        for call in (lambda:m.dataset("bad"), lambda:m.initialize("bad"),
                     lambda:m.forward(np.zeros((1,3)),self.theta),
                     lambda:m.loss_from_logits(np.zeros((4,1)),np.full((4,1),2)),
                     lambda:m.train("xor","tanh","fixed",0),
                     lambda:m.train("xor","tanh","fixed",1,-1),
                     lambda:m.Parameters.from_flat([0]), lambda:m.activate(np.zeros(1),"bad")):
            with self.assertRaises(ValueError):
                call()

    def test_evidence_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = m.run_experiment(tmp,epochs=2)
            self.assertEqual((meta["runs"],meta["states"],meta["gradient_checks"],meta["forward_checks"]),(7,21,204,12))
            self.assertTrue(meta["verification_passed"])
            with (Path(tmp)/"predictions.csv").open() as source:
                self.assertEqual(len(list(csv.DictReader(source))),28)


if __name__ == "__main__":
    unittest.main()
