# Verification protocol — Experiment 06

[← Mathematical report](../README.md) · [Code walkthrough](CODE_WALKTHROUGH.md)

## Environment

Python 3.12; NumPy 2.3.5; Matplotlib 3.10.8. Node.js 22 recommended for the independent browser logic test. No network or GPU required after dependency installation. Commands must be run from the project root.

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp06_svd_and_dimensionality_reduction.tests.test_svd_and_dimensionality_reduction -v
.\.venv\Scripts\python.exe -m experiments.exp06_svd_and_dimensionality_reduction.svd_and_dimensionality_reduction --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
.\.venv\Scripts\python.exe -m experiments.exp06_svd_and_dimensionality_reduction.visualize --evidence-dir local_runs/exp06_svd_and_dimensionality_reduction/verification --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
node experiments/exp06_svd_and_dimensionality_reduction/tests/browser_logic_test.js
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
~~~

Expected: 38 experiment-specific tests, 153 combined tests for the supplied six-study reference, 20 matrix rank observations, 12 PCA rank observations, 115 numerical checks and all PASS.

## Numerical criteria

```math
\lVert A-A_k\rVert_F=\sqrt{\sum_{j=k+1}^{q}\sigma_j^2},
\qquad
\lambda_j(C)=\frac{\sigma_j(Z)^2}{N-1}.
```

For the 115 recorded Python comparisons, the absolute error must not exceed 10⁻⁹. Each row in verification.csv records the tolerance and Boolean result. Tolerances are for these controlled scales; arbitrary inputs may require scale-aware criteria.

Check the following:

| Artifact | Expected result |
| :--- | :--- |
| matrix_rank_sweep.csv | 20 rows; known rank one residual ≈ 3.162278; rank two ≈ 1 |
| singular_values.csv | 41 rows; known spectrum 6, 3, 1; deficient spectrum 6, 3, near zero |
| pca_summary.csv | 12 rows; known two-component variance ≈ 0.987654 |
| pca_components.csv | 9 rows, covariance eigenvalues ordered in descending order |
| pca_data.csv, pca_scores.csv | 24 rows each (eight rows per configuration) |
| heldout_reconstruction.csv | Two rows, without refitting on either |
| verification.csv | 115 passed checks |
| edge_cases.json | Constant standardization rejected; zero matrix energy undefined |
| run_metadata.json | Counts match this protocol |
| Four PNGs | Axes, legends and identical grayscale panel limits |

## Manual lab checks

1. Open docs/index.html, follow Experiment 06.
2. Matrix: switch between each of the three spectra. Set rank zero, one and full. Verify zero matrix at zero, full reconstruction at rank three and residual close to zero.
3. PCA: choose known and select two components, verify ~98.7654% variance. Compare raw scale-sensitive and standardized at rank one. Confirm zero components reconstruct the mean.
4. Image: set rank four, verify 292 factor values and ~4.3836 ratio. Set rank 32, verify 2336 factor values and near-zero error. Rank zero has undefined compression ratio.
5. Click Reset. Verify default cases and ranks; confirm independent checks report PASS. On narrow or wide browsers, inspect chart labels and horizontal table scrolling. Scientific metrics should appear as mantissa × 10 with superscript.
6. After merge into main and successful Pages publication, repeat on hosted Pages.

The Node test validates the same HTML's script through a DOM/canvas mock, 53 internal comparisons and 32 Python rank rows. It cannot validate actual layout, fonts, accessibility with assistive technology or deployment status.

## Reproducibility caveats

On another BLAS implementation, components may flip signs or rotate in tied subspaces; small floating-point discrepancies are expected. Compare tolerances, spectra, projectors and reconstruction errors, not exact signed scores. Figure binaries and execution durations can differ across platforms. Keep generated files under local_runs rather than overwriting reference artifacts.
