# Experiment 01 — research log and decision record

## Research objective

Understand how gradient descent learns a linear relationship, identify the exact stability region, and independently verify the mathematical implementation. This is an educational reproduction of established mathematics rather than a novelty claim.

## Protocol (fixed reference run)

- Dataset: (-2,-4), (-1,-1), (0,2), (1,5), (2,8).
- Objective: average squared error, without the optional half factor.
- Initialization: weight and bias both zero.
- Optimizer: exact full-batch analytic gradients, simultaneous updates.
- Primary rates: 0.01, 0.10, 0.60; boundary checks: 0.25, 0.49, 0.50, 0.51.
- Budget: 60 updates, logging the initial state and each subsequent state.
- Predicted convergence boundary: strictly positive eta below 0.5.
- Verification: analytic recurrence of each parameter, independent finite differences at four points, tests of the boundary and invalid inputs.
- Metrics: parameter values, loss, gradients, theory discrepancy. No generalization or statistical significance claim.

## Calculation checkpoints

| Checkpoint | Exact target |
| --- | --- |
| Initial loss | 22 |
| Initial derivatives | (-12, -4) |
| First update at eta 0.1 | (1.2, 0.4) |
| First updated loss | 9.04 |
| Second update | (1.92, 0.72), loss 3.9712 |
| Unique global optimum | (3, 2), loss zero |
| Hessian | diag(4, 2) |
| Strict stability interval | 0 < eta < 0.5 |
| Boundary eta 0.5 | weight 0, 6, 0, 6...; bias 2 after first update; loss 18 thereafter |

## Initial execution and observed failure

The included reference run used Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8 on Linux. See the metadata and CSVs in `results/`.

The first verification attempt applied an overly strict general tolerance to all three quantities. For the purposely divergent 0.6 run, it failed at epoch 51 because enormous residuals amplify finite-precision cancellation when computing the mean bias gradient. The analytic trajectory remains valid in exact arithmetic. The numerical bias is not exactly 2 at the end (approximately 1.999999781); this is reported, not suppressed.

Resolution: preserve the observation-level algorithm and original float64 arithmetic; compare weight/loss within relative 1e-9 and absolute 1e-10; use a separate absolute 1e-6 tolerance for the bias with relative 1e-9. Export the maximum scaled discrepancy per run. Re-run all 12 tests and all trials. The discrepancy remains visible in evidence. These tolerances are justified for this 60-update diagnostic, not guaranteed for arbitrarily long divergent runs.

## Observed result

- 0.01: slow convergence, final MSE approximately 0.488372.
- 0.10: rapid primary-trial convergence, final MSE approximately 9.39417e-12.
- 0.60: divergence, final MSE approximately 6.174998e18.
- 0.49: alternating sign with decreasing error magnitude, final loss 0.134221.
- 0.50: oscillating weight error, stable nonzero loss 18.
- 0.51: alternating and increasing error magnitude, final loss 1991.926.
- 0.25: converges extremely rapidly on these particular observations (floating-point floor near zero).

The outcome agrees with the theoretical multipliers. It does not establish a new algorithm or real-world AI capability.

## Independent reproduction record — complete before portfolio publication

This is a template for **your** record. Do not claim the included reference execution was your own local run.

| Field | Your observation |
| --- | --- |
| Date and machine | To be completed by the portfolio owner |
| Python and dependency versions | To be completed |
| Test results | To be completed |
| Primary experiment output | To be completed |
| Unexpected behavior or error | To be completed |
| How you diagnosed and corrected it | To be completed |
| Git commit / release identifier | To be completed |

### Follow-up exercise

Choose one rate not in the reference run, such as 0.30. Before executing, compute the weight multiplier (1 − 4η), bias multiplier (1 − 2η), expected regime and predicted qualitative behavior. Then run:

```python
from experiments.exp01_gradient_descent.gradient_descent import gradient_descent, closed_form

rate = 0.30
history = gradient_descent(rate, 60)
print(history[1])
print(history[-1])
print(closed_form(rate, 60))
```

Compare your measured outputs and explain any discrepancy. Save this as a dated follow-up, without overwriting the reference result tables.

### Next research direction

Feature scaling changes the spectrum of the Hessian. For a scaled centered feature a*x, the Hessian becomes diag(4a², 2). Predict the new convergence interval before changing the data, and then verify it. This is the bridge to multivariable linear regression and conditioning.
