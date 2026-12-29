# Experiment 03 — Code walkthrough

Read alongside the [mathematical report](../README.md). The implementation uses NumPy for arithmetic and linear algebra; prediction, objective, derivatives and optimization are implemented explicitly.

## 1. Execution flow

```text
main()
  └── run(output_dir, epochs)
        ├── dataset("overlap" / "separable")
        ├── smoothness(...) and hessian(...)
        ├── newton_reference(...) where a finite optimum exists
        │   └── compare exact overlap and scalar ridge references
        ├── finite_difference_gradient(...)
        ├── finite_difference_hessian(...)
        ├── descent(...) for each of seven RunSpec configurations
        ├── probabilities(...), metrics(...), objective(...)
        ├── write_csv(...) and run_metadata.json
        └── visualize.plot_results(...)
```

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp03_logistic_regression.logistic_regression --output-dir local_runs/exp03_logistic_regression/verification
```

## 2. Data and design

`dataset` expands the four overlap group counts into 24 observations and creates a separate four-row separable design. Each row has an intercept column:

```math
\mathbf a_i^T=(1,x_{i1},x_{i2}),
\qquad z_i=\mathbf a_i^T\boldsymbol{\theta}.
```

The fixed groups were chosen to have empirical probabilities exactly matching $`\boldsymbol{\theta}_*=(0,\ln2,\ln3)^T`$. There is no random seed, data download, holdout set or real-world dataset.

## 3. Stable probability and BCE

`sigmoid` calculates the exponential only at a nonpositive argument. The two branches are mathematically equivalent:

```math
\sigma(z)=
\begin{cases}
1/(1+e^{-z}),&z\geq0,\\
e^z/(1+e^z),&z<0.
\end{cases}
```

`binary_cross_entropy` computes loss directly from logits:

```python
z = a @ theta
return float(np.mean(np.logaddexp(0., (1 - 2*y)*z)))
```

```math
L=\frac{1}{n}\sum_i \ln(1+e^{(1-2y_i)z_i}).
```

This prevents overflow from a direct positive exponential and avoids taking the logarithm of a probability rounded to zero. It also avoids subtraction of nearly equal large numbers for confident positive predictions.

`objective` adds $`\lambda\|w\|_2^2/2`$. The constant `PENALTY` contains zero for the intercept and one for each weight.

## 4. Gradient and Hessian

`gradient` implements the derivative derived in Section 4:

```math
\nabla J=\frac{1}{n}A^T(\mathbf p-\mathbf y)+\lambda P\boldsymbol{\theta}.
```

For numerical stability, the positive-label residual is calculated as minus sigmoid of the negative logit instead of subtracting one from a near-one probability.

```python
residual = np.where(y == 1, -sigmoid(-z), sigmoid(z))
return a.T @ residual / len(y) + ridge*PENALTY*theta
```

`hessian` constructs curvature weights and uses broadcasting to scale each row of the design matrix:

```python
weights = sigmoid(z)*sigmoid(-z)
return a.T @ (weights[:, None]*a) / len(a) + ridge*np.diag(PENALTY)
```

```math
H_J=\frac{1}{n}A^TRA+\lambda P,\qquad R_{ii}=p_i(1-p_i).
```

The diagonal matrix `R` is implicit in the broadcast operation, avoiding a dense observation-by-observation matrix. `smoothness` calculates the maximum eigenvalue of the global matrix bound; it does not assume that the Hessian remains constant.

## 5. Independent reference solutions

`newton_reference` obtains a finite stationary point using a Hessian linear solve and backtracking. It never calls `descent`. For the supplied separable unregularized design, it raises an explicit error rather than inventing a finite optimum.

```math
H_J\mathbf d=\nabla J,\qquad
\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_t-\alpha_t\mathbf d.
```

- The exact overlapping optimum is known from the constructed group proportions.
- The separable ridge problem reduces by symmetry to a one-dimensional equation. `separable_ridge_reference` independently bisects $`\lambda c-\sigma(-c)=0`$.
- The overlapping ridge reference is checked for near-zero gradient in a strictly convex objective.
- The unregularized separable problem has an infimum of zero but no finite optimum; gap fields remain blank for that run.

## 6. Gradient descent and numerical checks

The gradient update is explicit and simultaneous:

```python
theta -= rate*gradient(a, y, theta, ridge)
```

Each state is copied before continuing, so prior states cannot be accidentally overwritten by later in-place updates. `descent` rejects nonpositive rates, negative penalties, negative update counts and nonfinite resulting parameters.

`finite_difference_gradient` uses independent loss evaluations. `finite_difference_hessian` differentiates the already verified gradient numerically.

```math
g_j^{\mathrm{FD}}=
\frac{J(\boldsymbol{\theta}+\varepsilon\mathbf e_j)-
J(\boldsymbol{\theta}-\varepsilon\mathbf e_j)}{2\varepsilon}.
```

The 24 gradient and 72 Hessian checks are retained in the CSV files.

## 7. Metrics and thresholds

`metrics` uses the comparison `p >= threshold` to map probabilities to labels. It explicitly computes true positives, true negatives, false positives and false negatives before derived precision, recall, accuracy and F1. Brier score uses the original probabilities. Zero denominators give zero by convention. Threshold changes do not change the model's probability function or objective.

## 8. Evidence and visualization

`run` exports the complete trajectories and records the classification metrics using threshold 0.5. It asserts that every configuration inside the sufficient learning-rate interval has no objective increases greater than $`10^{-12}`$. It calculates an independent reference objective gap when a finite optimum is available.

`plot_results` takes real records, not fabricated curves. The probability field evaluates measured final coefficients on a grid. The plotted logarithmic floor only affects displayed axes, never the recorded values.

## 9. Browser implementation

The [offline laboratory](../../../docs/exp03_logistic_regression/index.html) is self-contained and uses no external scripts.

| Function | Responsibility |
| :--- | :--- |
| `dataset`, `sigmoid`, `softplus` | Fixed datasets and stable probability/loss computations |
| `objective`, `gradient`, `hessian` | Numerical objective and derivatives |
| `bound` | Sufficient limit for the two controlled symmetric designs |
| `metrics` | Confusion counts and derived metrics |
| `update`, `simulate`, `comparisons` | Iterative updates and seven independent reference runs |
| `fmt` | Textbook-style powers of ten |
| `boundaryPoints`, `plotDecision` | Decision line clipping and probability heatmap |
| `plotHistory` | Loss and norm trajectories |
| `reset`, `advance`, `render` | Interactive state and controls |

The threshold slider calls rendering without resetting or advancing training. The dataset, step size and penalty selectors reset the parameter state. The comparison table computes separate fixed runs at page load.

The automated JavaScript test executes the script in a lightweight DOM mock, verifies stable-run parity with reference Python values, checks qualitative aggressive-rate behavior, verifies threshold independence and exercises button handlers. It does not substitute for actual graphical browser testing.

## 10. Suggestions for independent experiments

- Derive the gradient at a nonzero parameter vector by hand and compare the CSV.
- Vary the ridge coefficient and use a finite-reference solver to compare stationarity.
- Increase learning rates above the sufficient bound and record whether each run actually increases loss.
- Add an independent validation dataset and compare held-out likelihood and classification metrics at different thresholds.
- Study the relation between the logistic gradient and the output-layer derivative of a neural network.

Use separate output directories and document configuration differences to preserve the reference evidence.
