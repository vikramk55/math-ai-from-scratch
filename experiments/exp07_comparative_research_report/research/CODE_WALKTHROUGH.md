# Code walkthrough — Experiment 07

[← Mathematical report](../README.md) · [Implementation](../comparative_research_report.py) · [Verification protocol](VERIFICATION.md)

## 1. Execution model

Experiment 07 is deliberately different from a standalone estimator: it is a read-only research synthesis with three additional numerical studies. It analyzes the output of Experiments 01–06. No earlier program files need to change. The CLI passes source root, layout and output directory to build_report. The default uses reference files under experiments; the continuous integration workflow chooses newly generated evidence under ci-results.

~~~python
m = build_report(args.source_root, args.source_layout, args.output_dir)
~~~

A reader can reproduce the synthesis with previously recorded evidence, or run all six prior CLIs first and point to their generated artifacts. The chosen layout fixes the path structure, so the reader does not silently mix fresh and reference results.

## 2. Evidence and validation helpers

Evidence.read takes a study number and filename, constructs the source path, and checks whether the file exists. It parses CSV using UTF-8, tolerating a byte-order mark. Empty files and malformed rows fail. A SHA-256 digest is calculated over the bytes of each consumed file, along with row count. The artifact is provenance information, not a cryptographic proof of correctness.

col converts one required numeric field for all rows into a NumPy vector. Rejecting NaN or infinity is important: a comparison involving NaN must not be treated as successful. flag parses the recorded Boolean representation strictly. group_rows partitions data by configuration. check_states verifies the complete ordered sequence of expected update indices, including initialization, instead of merely counting rows.

## 3. Grouped audit

Audit.close uses numeric arrays of equal shape, requires finite numbers, then computes absolute errors and tolerance ratios:

~~~python
delta = np.abs(a - b)
ratio = delta / (atol + rtol * np.abs(b))
passed = bool(np.all(ratio <= 1))
~~~

```math
r_i=\frac{|a_i-b_i|}{\varepsilon_a+\varepsilon_r|b_i|},
\qquad \max_i r_i\le1.
```

The absolute term handles quantities near zero; the relative term accounts for scale. The function records the group count of scalar comparisons, maximum absolute error, maximum ratio, both tolerance values and the pass flag.

Audit.truth converts Boolean tests to zeros and ones and checks agreement against ones with tolerance 0.5. Audit.count compares integer counts with tolerance 0.5, so a one-unit difference fails. These checks contribute to the total comparison count but do not create independent samples.

## 4. Read and audit the source experiments

- audit01 checks the seven rates, required number of states and exact stability labels. The explicit closed-form recurrence is recomputed for every recorded iterate. Recorded gradients and numerical derivatives are checked with their tolerances.
- audit02 reconstructs the dataset and feature transformations using the earlier code. Direct singular values of the transformed design supply an alternative curvature reference. Every recorded transformed parameter trajectory is replayed using the earlier gradient descent function. The original-unit parameters independently reproduce MSE.
- audit03 reexecutes the logit-space optimization below its sufficient learning-rate bound. At or above the bound, check_logistic_trajectory verifies zero initialization and each recorded update with the same tolerance (avoiding long-horizon roundoff amplification). It checks the objective and stored probability predictions. For rates inside the global sufficient bound, it checks that the objective does not increase beyond numerical tolerance. It checks finite-difference gradient and Hessian comparisons.
- audit04 replays the network loss, prediction and update from the complete parameter vectors. It intentionally uses the earlier classification convention with a logit tie tolerance of −10⁻¹². A naive threshold on rounded sigmoid probabilities can disagree near a tie.
- audit05 recalculates each coordinate and directional error, the mixed tolerance, normalized ratio and pass flag. It groups coordinate rows into the recorded audits. Correct probes should be accepted and injected faults rejected. It checks the local Taylor remainder and ascent/descent sign.
- audit06 checks 115 earlier verification flags against their tolerances, recomputes low-rank errors from the singular spectrum, checks retained energy and compares PCA tails and variance ratios.

These tests mix independent identities with replay using the original code. An independent identity can provide a different numerical route; a replay provides consistency, not an independent algorithm.

## 5. New mathematical bridge: spectral conditioning

In spectral_bridge the source implementation generates the design and applies the selected representation. The Experiment 06 thin_svd wrapper returns the singular values, and the Hessian spectrum is predicted explicitly:

~~~python
_, s, _ = svd.thin_svd(design)
eigen = np.sort(2*s*s / len(y))
kappa = eigen[-1]/eigen[0]
eta = 2/(eigen[-1]+eigen[0])
rho = (kappa-1)/(kappa+1)
~~~

```math
\lambda_j(H)=\frac{2\sigma_j(A)^2}{n},
\qquad
\eta_*=\frac{2}{\lambda_{\min}+\lambda_{\max}}.
```

NumPy's direct Hessian eigenspectrum is used as another numerical reference. The actual Experiment 02 optimizer runs 120 updates from zero. The ratio of final to initial MSE is checked against the quadratic worst-case bound:

```math
\frac{L_{120}}{L_0}\le\rho_*^{240}.
```

The data are exactly fitted in mathematical arithmetic. An additive roundoff allowance of 10⁻¹² is used for this inequality.

## 6. New mathematical bridge: common-design curvature

The curvature_bridge reuses the intercept-augmented overlap data from logistic regression. The MSE Hessian is constant; the BCE Hessian varies with theta. We compute both at c times the known logistic optimum for five values of c. At zero, the Hessians have an exact relationship:

```math
H_{\mathrm{MSE}}=8H_{\mathrm{BCE}}(\mathbf{0}).
```

At each scale, verify nonnegative minimum eigenvalue (within tolerance) and that the maximum is at most the global upper bound. No logistic training rate is assumed to be exact simply because a bound exists.

## 7. New mathematical bridge: prediction versus variance

rank_prediction_bridge uses the raw orthogonal design of Experiment 02, centers it, and computes the thin SVD. The original target and deliberate low-variance target are kept separate. For each k, a new score-space least-squares problem is solved:

~~~python
scores = z @ vt[:k].T
coef = np.linalg.lstsq(scores, centered, rcond=None)[0] if k else np.empty(0)
prediction = scores @ coef + target.mean()
~~~

The independent prediction formula uses the retained left singular vectors:

```math
\widehat{\mathbf{y}}=
\bar y\mathbf{1}+U_kU_k^T(\mathbf{y}-\bar y\mathbf{1}).
```

Prediction arrays must agree. The empirical MSE is divided by the target's own baseline MSE to calculate training R². Raw target MSE values are not mixed into a single ranking.

The counterexample deliberately defines the second target as ten times the third original feature. It lies entirely in the smallest-variance direction. At rank two retained input energy exceeds 99.99%, while that target's R² is zero.

## 8. Evidence generation and error propagation

build_report calls the six audits and three bridges, creates output CSVs and records metadata. The output guard refuses to write into input experiment directories. The dashboard payload records the exact reference data and computed bridge observations. If any grouped check fails, an AssertionError is raised after audit evidence is written so the caller sees a nonzero exit status and can inspect the failures.

The visualizer creates four PNG files. It reads generated dashboard_data.json, not a hand-maintained list of copied metrics. The optional --dashboard-js argument writes a JavaScript snapshot of that JSON (the normal figure run leaves committed dashboard files alone). For the log-axis spectral chart, near-zero results are floored only for display; actual CSV values remain unchanged.

## 9. Interactive JavaScript

The HTML loads the generated local snapshot script. No fetch request, remote API or Python backend is required.

- spectralModel recomputes the rate, spectral radius and loss bound from stored eigenvalues and the selected fraction.
- eigSym3 performs symmetric Jacobi rotations for the 3×3 Hessian. It accumulates eigenvalues on the diagonal and stops at a small off-diagonal tolerance.
- curvatureModel reconstructs the Gram and weighted Gram matrices directly from the four feature groups and their observation counts.
- rankModel independently derives explained input energy and target residuals from the known orthogonal variances and target contributions.
- render functions update labels, charts, rows and recorded controls. The reset restores the default comparison.
- fmt displays scientific values as mantissa × 10 followed by a superscript, without changing numerical data.

The Node test verifies the exact snapshot and the same script used by the HTML. It checks 59 numerical bridge fields against Python, then exercises controls and finite markup through a DOM mock. It does not certify visual behavior in a real browser.

## 10. Exercises for research preparation

1. Starting with the SVD of a design, derive its MSE Hessian spectrum without invoking automatic differentiation.
2. Explain why a perfectly conditioned quadratic takes one minimax update yet an ill-conditioned quadratic does not.
3. Identify why the ratio eight for MSE versus BCE only holds at zero parameters for this convention.
4. Calculate the low-variance target's rank-two residual manually and explain why it is a counterexample to the inference that explained variance guarantees downstream quality.
5. Intentionally change an isolated copy of a trajectory CSV. Run Experiment 07 against a temporary source layout and inspect the failure group; never corrupt the committed baseline.
6. Formulate a next hypothesis with matched comparison groups and an actual held-out evaluation.
