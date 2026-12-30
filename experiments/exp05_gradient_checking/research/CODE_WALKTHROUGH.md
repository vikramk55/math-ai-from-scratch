# Experiment 05 — Code walkthrough

[← Mathematical report](../README.md) · [Python implementation](../gradient_checking.py) · [Verification](VERIFICATION.md)

## 1. Entry points and responsibilities

| Function/file | Responsibility |
| :--- | :--- |
| `main()` | Parse the output directory, run the study and print verification results |
| `run_experiment()` | Export scalar, coordinate, directional, tolerance and descent evidence; enforce acceptance checks |
| `Objective` / `objectives()` | Bind existing prior-study loss and gradient functions and deterministic probes |
| `scalar_sample()` | Compute selected scalar approximation at encoded precision, detect invalid perturbations |
| `scalar_sweep()` | Enumerate both scalar functions, precisions, three methods and 17 steps |
| `finite_difference()` | Independent coordinate gradient from the scalar loss |
| `candidate_gradient()` | Inject controlled errors into a copied analytical gradient |
| `error_metrics()` | Absolute discrepancy, mixed tolerance and ratio |
| `direction_set()`, `directional_difference()` | Unit directions and independent directional slopes |
| `model_audit()` | Model-step sweep, four hypotheses per probe, coordinate and directional checks |
| `descent_study()` | First-order prediction and measured change along opposite directions |
| `edge_cases()` | Nondifferentiability and directional-check blind spot |
| `visualize.py` | Draw four figures from recorded data rather than retraining |
| [Tests](../tests/test_gradient_checking.py) | 34 Python test cases |
| [Interactive laboratory](../../../docs/exp05_gradient_checking/index.html) | Independent JavaScript calculations and controls |

## 2. Scalar numerical differentiation

For a smooth function,

```math
\begin{aligned}
D_F(h)&=\frac{f(x+h)-f(x)}h,\\
D_C(h)&=\frac{f(x+h)-f(x-h)}{2h},\\
D_R(h)&=\frac{4D_C(h/2)-D_C(h)}3.
\end{aligned}
```

The scalar implementation selects `np.float32` or `np.float64`, then encodes the point and step at that precision. It performs arithmetic explicitly in the selected precision. For the exponential, the comparator is `math.exp(float(x))`; for the quadratic it is `2 * float(x)`. Both compare with the derivative at the encoded input.

~~~python
plus, minus = dtype(x + step), dtype(x - step)
half = dtype(step / dtype(2))
points = [plus] if method == "forward" else [plus, minus]
if method == "richardson":
    points += [dtype(x + half), dtype(x - half)]
valid = len(set(float(v) for v in points + [x])) == len(points) + 1
~~~

If the perturbation collapses, the row has no estimate. A distinct-point step can still be inaccurate because the loss subtraction may lose significant digits.

The reference error includes truncation and roundoff:

```math
E(h)\approx Ah^p+\frac{Bu}{h}.
```

Here $`p`$ is the general method order (1, 2 or 4), $`u`$ is unit roundoff, and the constants depend on the objective and scale. This is a heuristic model, not an exact error guarantee.

## 3. Reusing the actual earlier implementations

The adapter imports Experiment 01's `loss_function()` and `calculate_gradients()`, Experiment 02's `loss()` and `gradient()`, Experiment 03's `objective()` and `gradient()`, and Experiment 04's `loss()` and `gradients()`.

For the neural networks, `Parameters.from_flat()` reconstructs the matrices and biases. The flattening order is W1, b1, W2, b2 in row-major order. Its second probe is three simultaneous updates from the fixed initialization at learning rate 0.3.

No source files from the earlier experiments are copied or modified. The audit tests the existing functions directly.

## 4. Independent coordinate gradient

```math
g_j^{\mathrm{num}}=\frac{L(\theta+h e_j)-L(\theta-h e_j)}{2h}.
```

~~~python
for j in range(len(theta)):
    plus, minus = theta.copy(), theta.copy()
    plus[j] += h
    minus[j] -= h
    if plus[j] == theta[j] or minus[j] == theta[j]:
        raise ValueError("Perturbation collapsed at coordinate " + str(j))
    result[j] = (loss(plus) - loss(minus))/(2*h)
~~~

The original vector is never mutated. Other coordinates stay fixed. The function calls only the supplied scalar loss rather than its analytical derivative. The routine checks input dimensionality, positive finite steps, collapsed perturbations and finite results.

The audit uses a fixed nominal step in binary64, so the realized floating-point perturbation can differ slightly from the nominal step.

## 5. Candidate fault injection and tolerance

`candidate_gradient()` returns a copy of the original gradient. The correct hypothesis is unchanged; sign flip and zero component choose the largest absolute coordinate; scale mismatch multiplies the complete vector by the observation count. The original loss used by the numerical checker never changes.

```math
\begin{aligned}
E_j&=|a_j-n_j|,\\
T_j&=10^{-7}+10^{-5}\max(|a_j|,|n_j|),\\
R_j&=\frac{E_j}{T_j}.
\end{aligned}
```

~~~python
difference = np.abs(a-n)
threshold = atol + rtol*np.maximum(np.abs(a), np.abs(n))
ratio = difference/threshold
~~~

A full candidate passes only if all component ratios are at most one. `audit_summary.csv` stores the worst ratio and coordinate; `coordinate_checks.csv` stores each component separately.

## 6. Directional checking

Using a unit vector $`v`$,

```math
\nabla L(\theta)^Tv
\approx
\frac{L(\theta+hv)-L(\theta-hv)}{2h}.
```

Three fixed directions are normalized (ones, alternating signs and ascending ramp). This complements rather than replaces the full coordinate audit. A direction may be orthogonal to an erroneous gradient component or combination of components.

## 7. Local Taylor prediction

With $`g\ne0`$, compare $`v=-g/\|g\|_2`$ and $`v=g/\|g\|_2`$ at four steps.

```math
\begin{aligned}
\Delta L_{\mathrm{pred}}&=h g^T v,\\
\Delta L_{\mathrm{actual}}&=L(\theta+hv)-L(\theta),\\
R(h)&=|\Delta L_{\mathrm{actual}}-\Delta L_{\mathrm{pred}}|.
\end{aligned}
```

Each perturbation is from the same original probe, not the previously perturbed vector. The code records both loss-change signs, and tests the approximate quadratic behavior of the remainder.

## 8. Independent browser computation

The browser implements five objectives using JavaScript arrays and scalar arithmetic, reusing the same data formulas and probe definitions. It does not read Python result CSVs at runtime and has no backend. The Node test loads the actual HTML script into a DOM mock, checks all 344 coordinate rows and 120 directional rows against recorded Python evidence, compares scalar validity and moderate-step binary64 estimates, and validates descent results and UI control logic.

The browser's binary32 emulation rounds arithmetic with `Math.fround`. Its exponential library may differ in rounding from NumPy, especially in the cancellation-dominated regime.

## 9. Common implementation errors

| Error | Diagnostic |
| :--- | :--- |
| Perturbing all coordinates at once and calling it a coordinate gradient | Actually a directional check |
| Reusing and mutating the original parameter array | Subsequent differences evaluate different base points |
| Perturbing the loss without its regularization term | Objective mismatch, not necessarily a gradient bug |
| Applying a gradient scaling fault to the numerical loss too | Removes independence and may hide the fault |
| Choosing the smallest possible h | Roundoff amplification or collapsed input |
| Assuming Richardson is always more accurate | Higher truncation order does not eliminate roundoff |
| Comparing only pure relative error | Unreliable near zero |
| Treating one passing projection as proof | Directional blind spot |
| Treating central zero at a kink as a true derivative | One-sided limits disagree |
| Concluding a local descent observation proves convergence | Nonconvex training and arbitrary rates require separate analysis |
