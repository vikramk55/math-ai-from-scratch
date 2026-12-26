# Experiment 02 — Code walkthrough

Read the [mathematical report](../README.md) alongside the implementation. The entry point is `multivariable_linear_regression.py`. Every numerical operation is explicit; NumPy is used for arrays and linear algebra, not for a fitted regression estimator.

## 1. Execution flow

```text
main()
  └── run(output_dir, epochs)
        ├── dataset(geometry)
        ├── fit_transform(X, representation)
        ├── transform.apply(X) → design_matrix(...)
        ├── curvature(A)
        ├── normal_solution(A, y) and svd_solution(A, y)
        ├── gradient(...) versus finite_difference(...)
        ├── descent(...) versus analytical_trajectory(...)
        ├── transform.raw_parameters(...)
        ├── write_csv(...) and rank_diagnostic()
        └── visualize.plot_results(...)
```

Run from the repository root (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --output-dir local_runs/exp02_multivariable_linear_regression/verification
```

## 2. Data and design

`dataset` builds orthogonal vectors using repeat/tile and forms the original feature matrix. The target is produced from the fixed, known parameter vector rather than fitted from arbitrary values.

`design_matrix` prepends an all-ones column. With three feature columns, the resulting matrix has four columns, in intercept-first order.

```math
A=[\mathbf 1\;\;X],\qquad \mathbf y=A\boldsymbol{\theta}_*
```

Inspect `results/dataset_orthogonal.csv` and `results/dataset_correlated.csv` for the actual rows.

## 3. Transformation and reverse mapping

`fit_transform` returns a `Transform` containing mean, scale and whitening matrix. Raw uses identity operations; standardized uses population column standard deviation; whitened additionally computes the eigendecomposition of standardized covariance.

```python
z = (x - mean) / scale
eig, q = np.linalg.eigh(z.T @ z / len(z))
w = (q * (1/np.sqrt(eig))) @ q.T
```

Broadcasting multiplies each eigenvector column by its inverse square-root eigenvalue. The product reconstructs a symmetric matrix. `Transform.apply` multiplies standardized rows by that matrix. `raw_parameters` applies the inverse coefficient mapping derived in the report, including the intercept correction.

## 4. Loss, gradient and Hessian

```python
r = a @ theta - y
return float(r @ r / len(y))
```

The residual vector is length eight. The gradient returns four values:

```python
return 2 * (a.T @ (a @ theta - y)) / len(y)
```

```math
\nabla L=\frac{2}{n}A^T(A\boldsymbol{\theta}-\mathbf y),\qquad
H=\frac{2}{n}A^TA.
```

Use `hessian` to compute the latter. The result is symmetric; `curvature` uses `eigvalsh` to get ordered eigenvalues, condition number and rate formulas. It requires a positive-definite Hessian.

## 5. Reference solutions

`normal_solution` checks matrix rank before solving the normal equations. A singular design is rejected. The numerical implementation intentionally does not compute a matrix inverse.

`svd_solution` calls `numpy.linalg.lstsq` independently. Both solutions are converted to the original basis and checked against the known data-generating parameters. Solver output is summarized in `solver_checks.csv`.

## 6. Gradient descent and independent trajectory

`descent` begins with the all-zero parameters unless an initial vector is supplied. It copies every state, updates all components together, and rejects nonfinite iterates.

```python
theta = theta - eta * gradient(a, y, theta)
```

`analytical_trajectory` computes the reference solution via least squares, the Hessian eigenvectors and eigenvalues, and the predicted sequence using eigenmode multipliers. It does not call `descent`.

```math
\mathbf{e}_t = Q\,\mathrm{diag}\!\left((1-\eta\lambda_j)^t\right)Q^T\mathbf{e}_0.
```

The implementation checks every state using the infinity-norm error divided by the greater of one and the reference vector's infinity norm. This is useful for diverging iterates because their magnitude grows. Absolute errors are also recorded.

## 7. Finite differences

`finite_difference` perturbs one component at a time around two fixed probe vectors. This independently uses the loss function, not the analytical gradient. The report contains all 40 component comparisons.

## 8. Experiment orchestration and evidence

`run` loops over five geometry/representation pairs. Each has one best-constant-rate run; correlated standardized additionally has three stability runs. For each state it stores transformed and original-scale parameters, MSE and analytic error. The threshold-crossing field is blank if no state reaches $`10^{-6}`$. The rank-deficient diagnostic appends a duplicate first feature and constructs another coefficient vector differing by a null direction.

`visualize.plot_results` consumes measured summaries and trajectories; it does not regenerate idealized loss curves. The log-plot floor is only a drawing convention. All CSV values retain their full serialized numerical precision.

## 9. Browser implementation

The self-contained [HTML laboratory](../../../docs/exp02_multivariable_linear_regression/index.html) uses independently written JavaScript routines:

| Function | Role |
| :--- | :--- |
| `dataset`, `makeCase` | Build the same data and represented design |
| `eigh` | Symmetric Jacobi eigensolver |
| `mse`, `update` | Direct loss and vector gradient update |
| `raw` | Back-transform parameter estimates |
| `simulate`, `comparisons` | Independently compute the eight default runs |
| `fmt` | Format large/small numbers as multiplication by powers of ten |
| `reset`, `advance`, `render` | Maintain interactive state and update the output |
| `plotLoss`, `plotSpectrum` | Draw responsive SVG charts |

The Node test executes the embedded script with a minimal document mock and compares the default results with the Python reference. Real browser layout is a separate manual check.

## 10. Exercises

- Change the correlation from 0.95 to a value closer to one and predict the standardized Hessian condition number before execution.
- Derive the first update for the correlated raw design directly from the generated CSV.
- Change only the initial parameters and test whether the rate minimizing finite-step loss changes.
- Add noise and a proper independent test set; contrast prediction error with coefficient recovery.
- Compare costs of standardization and whitening as feature dimension increases.

Keep altered experiments under a separate output path, document all assumptions, and preserve the reference run.
