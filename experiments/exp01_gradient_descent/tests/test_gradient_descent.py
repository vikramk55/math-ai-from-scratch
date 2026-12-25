"""Deterministic tests; run python -m unittest discover -s experiments/exp01_gradient_descent/tests -v."""

import unittest

import numpy as np

from experiments.exp01_gradient_descent.gradient_descent import (
    X, Y, calculate_gradients, closed_form, convergence_limit,
    gradient_descent, hessian, loss_function, numerical_gradients, theory_regime,
)


class GradientDescentTests(unittest.TestCase):
    def test_dataset(self):
        np.testing.assert_array_equal(Y, 3 * X + 2)

    def test_initial_loss(self):
        self.assertEqual(loss_function(0, 0), 22.0)

    def test_exact_optimum(self):
        self.assertEqual(loss_function(3, 2), 0.0)
        self.assertEqual(calculate_gradients(3, 2), (0.0, 0.0))

    def test_initial_gradients(self):
        self.assertEqual(calculate_gradients(0, 0), (-12.0, -4.0))

    def test_central_difference(self):
        for w, b in [(0, 0), (0.7, -0.3), (1.2, 0.4), (3, 2)]:
            with self.subTest(w=w, b=b):
                np.testing.assert_allclose(
                    calculate_gradients(w, b), numerical_gradients(w, b),
                    atol=1e-7, rtol=1e-7,
                )

    def test_first_update(self):
        start, final = gradient_descent(0.1, 1)
        self.assertEqual(start.epoch, 0)
        self.assertEqual(final.epoch, 1)
        np.testing.assert_allclose([final.w, final.b, final.loss], [1.2, 0.4, 9.04])

    def test_sixty_updates_and_primary_regimes(self):
        slow = gradient_descent(0.01)
        fast = gradient_descent(0.1)
        divergent = gradient_descent(0.6)
        self.assertEqual(len(slow), 61)
        self.assertLess(fast[-1].loss, 1e-10)
        self.assertLess(fast[-1].loss, slow[-1].loss)
        self.assertGreater(divergent[-1].loss, 1e18)
        self.assertTrue(all(a.loss >= b.loss for a, b in zip(fast, fast[1:])))

    def test_closed_form_all_rates_and_epochs(self):
        for rate in [0.01, 0.1, 0.25, 0.49, 0.5, 0.51, 0.6]:
            for state in gradient_descent(rate):
                w, b, loss = closed_form(rate, state.epoch)
                np.testing.assert_allclose([state.w, state.loss], [w, loss], atol=1e-10, rtol=1e-9)
                self.assertAlmostEqual(state.b, b, delta=1e-6)

    def test_hessian_and_limit(self):
        np.testing.assert_allclose(hessian(), [[4, 0], [0, 2]])
        self.assertEqual(convergence_limit(), 0.5)

    def test_boundary_oscillates(self):
        trace = gradient_descent(0.5, 4)
        np.testing.assert_allclose([s.w for s in trace], [0, 6, 0, 6, 0])
        self.assertEqual(trace[-1].loss, 18)
        self.assertEqual(theory_regime(0.5), "boundary (non-convergent)")
        self.assertEqual(theory_regime(0.49), "convergent")
        self.assertEqual(theory_regime(0.51), "divergent")

    def test_zero_updates(self):
        self.assertEqual(len(gradient_descent(0.1, 0)), 1)

    def test_invalid_configuration(self):
        for rate in [0.0, -0.1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                gradient_descent(rate)
        for epochs in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                gradient_descent(0.1, epochs)
        for h in [0, -1, float("inf")]:
            with self.assertRaises(ValueError):
                numerical_gradients(0, 0, h)


if __name__ == "__main__":
    unittest.main()
