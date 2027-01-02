# Verification protocol — Experiment 07

[← Comparative report](../README.md) · [Code walkthrough](CODE_WALKTHROUGH.md) · [Research log](RESEARCH_LOG.md)

## Environment and command sequence

Python 3.12; NumPy 2.3.5; Matplotlib 3.10.8; Node.js 22 recommended. Run from the repository root and reuse its requirements.txt. No GPU or remote service is necessary.

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp07_comparative_research_report.tests.test_comparative_research_report -v
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.comparative_research_report --output-dir local_runs/exp07_comparative_research_report/verification
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.visualize --evidence-dir local_runs/exp07_comparative_research_report/verification --output-dir local_runs/exp07_comparative_research_report/verification
node experiments/exp07_comparative_research_report/tests/browser_logic_test.js
~~~

Expected: 36 focused tests, 189 combined tests, 27 input CSVs, 450/450 grouped checks, 83,614 scalar/Boolean comparisons, five spectral rows, five curvature rows and eight rank-prediction rows. Four PNGs generated and 59 independent browser bridge comparisons passed.

## Cross-platform aggressive-rate verification

For the Experiment 03 overlap_aggressive run (learning rate 20, above the sufficient global limit of approximately 6.857143), the audit verifies the zero initial state and all 200 local gradient updates rather than insisting on an identical full numerical replay. Both numeric tolerances remain 10⁻⁸. A deliberately incorrect initialization or transition fails the test. The group retains 603 parameter comparisons, and all other recorded logistic metrics remain checked. Inside the sufficient bound, the original full replay is retained.

## Fresh evidence protocol

Regenerate each prior experiment with its default parameters using its README. Store the six output directories as local_runs/expNN_name/verification. Then:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.comparative_research_report --source-root local_runs --source-layout verification --output-dir local_runs/exp07_comparative_research_report/fresh_verification
~~~

For the CI hierarchy ci-results/expNN_name/ use --source-layout flat. Do not compare raw hashes across platforms as if they were approximations of numerical equality; they identify actual bytes.

## Source file coverage

| Study | Consumed files |
| :--- | :--- |
| 01 | summary.csv, trajectories.csv, gradient_checks.csv |
| 02 | summary.csv, trajectories.csv, geometry.csv, gradient_checks.csv, solver_checks.csv |
| 03 | summary.csv, trajectories.csv, gradient_checks.csv, hessian_checks.csv, predictions.csv |
| 04 | summary.csv, trajectories.csv, gradient_checks.csv, forward_checks.csv |
| 05 | audit_summary.csv, coordinate_checks.csv, directional_checks.csv, scalar_sweep.csv, descent_validation.csv |
| 06 | matrix_rank_sweep.csv, singular_values.csv, pca_summary.csv, pca_components.csv, verification.csv |

The 27-file source manifest includes the exact row counts and digests. The audit is targeted, not a complete re-verification of every file in earlier folders; each prior experiment has its own full independent tests.

## Acceptance criteria

```math
\lambda_i(H_{\mathrm{MSE}})=2\sigma_i(A)^2/n,\qquad
\rho_*=\frac{\kappa-1}{\kappa+1}.
```

```math
H_{\mathrm{MSE}}=8H_{\mathrm{BCE}}(\mathbf0),\qquad
0\preceq H_{\mathrm{BCE}}(\boldsymbol{\theta})
\preceq A^TA/(4n).
```

```math
\mathrm{EVR}_{1:2}=\frac{101}{101.01},
\qquad R^2_{\mathrm{low},2}=0.
```

Every comparison uses its explicit tolerance. A group passes if max_tolerance_ratio ≤ 1. Review audit_checks.csv for all groups; never use a PASS message without confirming the process exited successfully. New rank-three prediction errors should be near zero. Exact roundoff varies by numerical library.

## Manual browser protocol

1. Open docs/index.html and select Experiment 07. Confirm seven total completed lab links and future directions marked planned.
2. Open the Experiment 07 page and verify the reference overview (450/450 audit groups).
3. Choose correlated raw and whitened designs. Inspect the recorded condition numbers. Move the rate slider to 1.0 of the strict rate limit, then above it; the regime should change from boundary to unstable worst-case. At zero updates the loss-ratio bound must equal one.
4. Move the curvature scale from zero to ten. At zero, the MSE maximal eigenvalue is eight times BCE. The BCE upper bound remains fixed.
5. Select low-variance target at rank two: input variance ≈ 99.9901%, R² = 0%. At rank three R² = 100%. Select original target at rank two: R² ≈ 99.6337%.
6. Switch all recorded panels. Check that numbers use superscript powers of ten, and that tables can scroll horizontally on small screens.
7. Click reset. Confirm the status reports 59 independent browser bridge comparisons: PASS. This refers to numerical consistency, not live Python verification.
8. After main is merged and Pages deploys, repeat these checks using the hosted URL.

Additional display checks: the spectral comparison labels bar lengths as log₁₀(κ), while the labels show κ. A condition number of one therefore has zero log bar length. The measured final/initial MSE and theoretical exact-arithmetic bound are distinct. When a positive computed bound underflows to zero in binary64, the display marks it as underflow; the stored evidence stays unchanged. The gradient descent panel reports final MSE, not a normalized loss ratio. Chart, metric and table values use six significant digits with superscript scientific notation when needed. Text and numerical header/cell alignment is checked for all recorded tables. Browser parity requires finite numerical inputs and uses absolute tolerance 10⁻¹² plus relative tolerance 10⁻⁸ times the magnitude of the reference; malformed or incorrect reference values fail the check. These browser checks are distinct from the Python cross-study audit tolerances.

The JavaScript test uses mocked UI elements. It cannot verify actual browser layout, fonts, responsiveness, screen-reader behavior or production publishing state.

## Failure and edge-case handling

Missing CSV, malformed row, nonfinite compared numeric input, invalid Boolean, nonmatching shape or failed numeric checks cause a nonzero Python exit. Unexpected update indices and incorrect counts fail grouped assertions. Output paths inside the six source experiments are rejected. The tests deliberately corrupt a temporary copy of a trajectory to verify failure detection.

## Interpretation

Small floating-point discrepancies are expected; inspect comparison tolerances instead of byte-identical numeric strings. The counted assertions are not statistical observations. Direct replay uses earlier implementations and independent identities where appropriate, so passing does not constitute exhaustive independent scientific validation.
