# Experiment 07 — Comparative Research Report

[← Research collection](../../README.md) · [Interactive comparative laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp07_comparative_research_report/) · [Source implementation](comparative_research_report.py) · [Code walkthrough](research/CODE_WALKTHROUGH.md)

> **Reproducible synthesis of Experiments 01–06.** The study connects gradient descent, multivariable regression, logistic regression, backpropagation, gradient checking and SVD/PCA through common mathematical principles. It audits recorded evidence, reexecutes mathematical checks against the earlier implementations, and performs three additional controlled comparisons. It is a first-principles research preparation study, not a claim of a new learning algorithm or superiority on real-world benchmarks.

| Scope | Method | Recorded evidence |
| :--- | :--- | :--- |
| Cross-study audit | Read-only CSV provenance, replay and formula-based consistency checks | 27 source CSV files; 450/450 grouped checks |
| Numerical coverage | Mixed tolerance comparisons over actual recorded states, gradients and residuals | 83,614 scalar/Boolean comparisons, not independent samples |
| Spectral bridge | Connect design SVD, Hessian, condition number and quadratic convergence | 5 controlled representations; 120 updates each |
| Curvature bridge | Compare MSE and BCE Hessians on the identical feature design | 5 parameter scales |
| Prediction bridge | PCA reconstruction versus target fit on the same orthogonal features | 8 rank/target configurations |
| Reproducibility | NumPy, Matplotlib, standalone HTML and independent JavaScript formulas | 36 Python tests, 59 browser comparisons, 4 figures |

**Contents:** [Quick start](#1-quick-start) · [Research questions](#2-research-questions-and-methodology) · [Common mathematical framework](#3-common-mathematical-framework) · [Optimization and spectral geometry](#4-optimization-and-spectral-geometry) · [Logistic regression and backpropagation](#5-logistic-regression-and-backpropagation) · [Gradient reliability](#6-gradient-reliability-and-numerical-precision) · [SVD and predictive relevance](#7-svd-pca-and-predictive-relevance) · [Verification](#8-verification-and-reproducibility) · [Interactive laboratory](#9-interactive-laboratory) · [Findings](#10-comparative-findings-and-limitations) · [Repository layout](#11-repository-layout) · [Research roadmap](#12-next-research-directions)

## 1. Quick start

Run from the repository root, which contains requirements.txt, experiments/ and docs/. This experiment is deliberately dependent upon the six earlier experiments and their recorded results. Do not install it in an empty repository without them.

### Windows PowerShell

Reuse the project-local virtual environment created in earlier experiments. If missing, create it once:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Run the experiment-specific tests, comparative study, figure generator and browser logic test:

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp07_comparative_research_report.tests.test_comparative_research_report -v
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.comparative_research_report --output-dir local_runs/exp07_comparative_research_report/verification
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.visualize --evidence-dir local_runs/exp07_comparative_research_report/verification --output-dir local_runs/exp07_comparative_research_report/verification
node experiments/exp07_comparative_research_report/tests/browser_logic_test.js
Start-Process .\docs\exp07_comparative_research_report\index.html
~~~

Expected:

~~~text
Ran 36 tests
OK
Audited 27 source CSVs: 450/450 groups passed (83614 scalar/Boolean comparisons).
New bridge observations: 5 spectral, 5 curvature, 8 rank-prediction.
Cross-study evidence audit and mathematical bridge checks: PASS
Generated four cross-study figures.
Dashboard snapshot, 59 independent bridge comparisons, controls, reset and textbook notation: PASS
~~~

The audit prints the actual output directory. Test timing varies by machine. The default input is the recorded reference results from Experiments 01–06. Generated evidence goes under local_runs/ instead of overwriting the reference files.

### macOS / Linux

~~~bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest experiments.exp07_comparative_research_report.tests.test_comparative_research_report -v
./.venv/bin/python -m experiments.exp07_comparative_research_report.comparative_research_report --output-dir local_runs/exp07_comparative_research_report/verification
./.venv/bin/python -m experiments.exp07_comparative_research_report.visualize --evidence-dir local_runs/exp07_comparative_research_report/verification --output-dir local_runs/exp07_comparative_research_report/verification
node experiments/exp07_comparative_research_report/tests/browser_logic_test.js
~~~

Open [the local laboratory](../../docs/exp07_comparative_research_report/index.html) directly in a browser. Python 3.12 and the pinned NumPy/Matplotlib dependencies are sufficient; Node.js 22 is recommended for the JavaScript test only. No GPU, API key, backend server, machine learning framework or external dataset is required.

### Reproduce with fresh evidence from Experiments 01–06

The default audit checks the committed artifacts. To verify the full pipeline, regenerate the six earlier experiments with their default configurations. Each runner is executed separately; the flags below match the previous experiments. The final command reads the fresh output rather than the committed reference results.

~~~powershell
.\.venv\Scripts\python.exe -m experiments.exp01_gradient_descent.gradient_descent --output-dir local_runs/exp01_gradient_descent/verification
.\.venv\Scripts\python.exe -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --output-dir local_runs/exp02_multivariable_linear_regression/verification
.\.venv\Scripts\python.exe -m experiments.exp03_logistic_regression.logistic_regression --output-dir local_runs/exp03_logistic_regression/verification
.\.venv\Scripts\python.exe -m experiments.exp04_neural_network_backpropagation.neural_network_backpropagation --output-dir local_runs/exp04_neural_network_backpropagation/verification
.\.venv\Scripts\python.exe -m experiments.exp05_gradient_checking.gradient_checking --output-dir local_runs/exp05_gradient_checking/verification
.\.venv\Scripts\python.exe -m experiments.exp06_svd_and_dimensionality_reduction.svd_and_dimensionality_reduction --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.comparative_research_report --source-root local_runs --source-layout verification --output-dir local_runs/exp07_comparative_research_report/fresh_verification
~~~

Three supported layouts are:

| Source layout | Source root | Location of Experiment 01 evidence |
| :--- | :--- | :--- |
| reference (default) | experiments | exp01_gradient_descent/results/ |
| verification | local_runs | exp01_gradient_descent/verification/ |
| flat | ci-results (or a custom directory) | exp01_gradient_descent/ |

The study intentionally checks exact default row counts and update indices. Evidence generated with custom epoch counts is outside this protocol and should produce a failure rather than being quietly accepted as equivalent.

## 2. Research questions and methodology

### 2.1 Main research questions

1. Why can gradient descent converge slowly even when its step size is mathematically stable?
2. How do the singular values of a design matrix determine least-squares curvature and optimization speed?
3. What changes when the loss is binary cross-entropy instead of MSE but the design matrix is held fixed?
4. Why can an accurately implemented gradient still lead to a poor training outcome?
5. Can an unsupervised dimensionality reduction retain almost all input variance yet lose the entire signal for a predictive task?
6. How should numerical and experimental evidence be verified before making a research claim?

### 2.2 Evidence coverage — not a cross-task leaderboard

| Experiment | Principal mathematical result | Controlled evidence |
| :--- | :--- | :--- |
| [01 — Gradient descent](../exp01_gradient_descent/README.md) | Exact quadratic stability boundary | 7 rates, 427 states, 4 derivative probe rows |
| [02 — Matrix regression](../exp02_multivariable_linear_regression/README.md) | Hessian conditioning and spectral radius | 8 runs, 968 states, 40 gradient rows |
| [03 — Logistic regression](../exp03_logistic_regression/README.md) | Bernoulli likelihood, convexity, global sufficient bound | 7 runs, 1,407 states, 24 gradient and 72 Hessian entries |
| [04 — Backpropagation](../exp04_neural_network_backpropagation/README.md) | Chain rule, nonlinear XOR capacity and initialization | 7 runs, 3,507 states, 204 gradient and 12 forward checks |
| [05 — Gradient checking](../exp05_gradient_checking/README.md) | Central differences and diagnostic tolerance | 204 scalar rows, 344 coordinate rows, 120 directional rows |
| [06 — SVD/PCA](../exp06_svd_and_dimensionality_reduction/README.md) | Optimal matrix residual and covariance variance | 20 matrix rank rows, 12 PCA rank rows, 115 numerical checks |

Across the first four optimization studies, 29 runs generate 6,309 recorded states, including initialization in each run. This sum describes evidence volume, **not** independent samples or an estimate of statistical confidence. The derivative rows also have different semantics: one row in Experiment 01 contains two coordinate derivatives whereas Experiment 02 uses one parameter per row. The inventory deliberately keeps those units visible.

The earlier studies used different objectives, dimensions, target distributions and step budgets. For example, an MSE of 0.05 and a BCE of 0.05 cannot be ranked as identical performance. Neither can training accuracy on four XOR observations and accuracy on a different logistic regression dataset establish comparative generalization.

The additional bridge studies avoid this mistake by fixing the relevant data and varying one justified mathematical property at a time.

### 2.3 Explicit predictions and acceptable evidence

| Bridge | Mathematical prediction | Verification |
| :--- | :--- | :--- |
| Spectral | Hessian eigenvalues equal squared design singular values times 2/n; conditioning changes the worst-case rate | Direct SVD, Hessian eigenspectrum, actual gradient descent and theoretical bound |
| Curvature | At zero logits and on the same design, MSE Hessian is eight times BCE Hessian; BCE curvature never exceeds its global upper matrix | Direct Hessians at five parameter scales |
| Prediction | The leading two PCs of the orthogonal raw design retain >99.99% of input variance, but a target aligned entirely with the discarded direction has zero training R² | Least squares on PCA scores versus independent orthogonal projection |

These are mathematical expectations derived from the constructed inputs, not an externally preregistered statistical study. No hypothesis is supported solely by a chart. The checks record their numerical tolerances.

## 3. Common mathematical framework

### 3.1 Model, parameters, data and empirical loss

Let a dataset contain n observations. Each feature vector has d entries:

```math
X=\begin{bmatrix}
\mathbf{x}_1^T\\
\mathbf{x}_2^T\\
\vdots\\
\mathbf{x}_n^T
\end{bmatrix}\in\mathbb{R}^{n\times d},
\qquad
\mathbf{y}=\begin{bmatrix}y_1\\\vdots\\y_n\end{bmatrix}.
```

A parameterized model produces predictions:

```math
\widehat y_i=f_{\boldsymbol{\theta}}(\mathbf{x}_i).
```

For an observation loss, the empirical objective is

```math
L(\boldsymbol{\theta})
=\frac{1}{n}\sum_{i=1}^{n}\ell(\widehat y_i,y_i).
```

The parameter vector may represent a slope and bias (Experiment 01), a vector of coefficients (02 and 03), or all neural-network weights and biases (04).

The gradient is the vector of partial derivatives:

```math
\nabla L(\boldsymbol{\theta})=
\begin{bmatrix}
\frac{\partial L}{\partial\theta_1}\\
\frac{\partial L}{\partial\theta_2}\\
\vdots\\
\frac{\partial L}{\partial\theta_p}
\end{bmatrix}.
```

The Hessian contains second-order partial derivatives:

```math
H(\boldsymbol{\theta})=
\begin{bmatrix}
\frac{\partial^2 L}{\partial\theta_1^2}&\cdots&
\frac{\partial^2 L}{\partial\theta_1\partial\theta_p}\\
\vdots&\ddots&\vdots\\
\frac{\partial^2 L}{\partial\theta_p\partial\theta_1}&\cdots&
\frac{\partial^2 L}{\partial\theta_p^2}
\end{bmatrix}.
```

Under continuous second derivatives the mixed partials agree, making H symmetric.

### 3.2 Derivation of gradient descent from directional change

For a small displacement d, first-order Taylor expansion gives

```math
L(\boldsymbol{\theta}+\mathbf{d})=
L(\boldsymbol{\theta})+\nabla L(\boldsymbol{\theta})^T\mathbf{d}
+o(\lVert\mathbf{d}\rVert_2).
```

If d has fixed small length, the Cauchy–Schwarz inequality gives

```math
\nabla L(\boldsymbol{\theta})^T\mathbf{d}
\ge-\lVert\nabla L(\boldsymbol{\theta})\rVert_2\lVert\mathbf{d}\rVert_2.
```

Equality occurs for a displacement opposite to a nonzero gradient. Choosing a step proportional to that gradient yields

```math
\boxed{\boldsymbol{\theta}_{t+1}
=\boldsymbol{\theta}_t-\eta\nabla L(\boldsymbol{\theta}_t)},\qquad\eta>0.
```

The learning rate controls step length. A negative gradient direction is locally descending, but an excessively large finite step can overshoot. A zero gradient gives no first-order motion; this does not necessarily establish a global minimum in a nonconvex problem.

### 3.3 A common descent guarantee

Assume the Hessian's largest eigenvalue along a line segment is at most M, with M positive. Taylor's formula with integral remainder gives

```math
L(\boldsymbol{\theta}+\mathbf{d})
\le L(\boldsymbol{\theta})
+\nabla L(\boldsymbol{\theta})^T\mathbf{d}
+\frac{M}{2}\lVert\mathbf{d}\rVert_2^2.
```

Substitute the update displacement:

```math
\begin{aligned}
\mathbf{d}&=-\eta\nabla L(\boldsymbol{\theta}),\\
\nabla L^T\mathbf{d}&=-\eta\lVert\nabla L\rVert_2^2,\\
\lVert\mathbf{d}\rVert_2^2&=\eta^2\lVert\nabla L\rVert_2^2.
\end{aligned}
```

Therefore

```math
\boxed{
L(\boldsymbol{\theta}-\eta\nabla L)
\le L(\boldsymbol{\theta})
-\eta\left(1-\frac{M\eta}{2}\right)\lVert\nabla L\rVert_2^2}.
```

For a nonstationary point a sufficient positive coefficient is

```math
0<\eta<\frac{2}{M}.
```

This links the exact quadratic limit of Experiment 01 and a sufficient global bound of Experiment 03. The distinction is essential: for a positive-definite quadratic the spectral result is exact for convergence from arbitrary initializations, whereas for nonlinear losses the global bound is sufficient, not necessarily necessary.

## 4. Optimization and spectral geometry

### 4.1 Recover Experiment 01 by algebra

The dataset is x = −2, −1, 0, 1, 2 with target y = 3x + 2. The prediction is wx + b. Since the mean x is zero and mean squared x is two, the mean squared error reduces to

```math
\begin{aligned}
L(w,b)&=\frac15\sum_{i=1}^{5}(wx_i+b-3x_i-2)^2\\
&=\frac15\sum_{i=1}^{5}
\left[(w-3)^2x_i^2+2(w-3)(b-2)x_i+(b-2)^2\right]\\
&=2(w-3)^2+(b-2)^2.
\end{aligned}
```

Taking partial derivatives:

```math
\frac{\partial L}{\partial w}=4(w-3),\qquad
\frac{\partial L}{\partial b}=2(b-2).
```

The other coordinate is treated as constant. Its derivative vanishes only where it is independent of the coordinate being differentiated. The Hessian is

```math
H=\begin{bmatrix}4&0\\0&2\end{bmatrix}.
```

Let the parameter errors be

```math
e_{w,t}=w_t-3,\qquad e_{b,t}=b_t-2.
```

Substituting the gradient descent rule:

```math
\begin{aligned}
e_{w,t+1}
&=w_t-\eta\,4(w_t-3)-3\\
&=(1-4\eta)e_{w,t},\\
e_{b,t+1}&=(1-2\eta)e_{b,t}.
\end{aligned}
```

Iteration gives

```math
e_{w,t}=(1-4\eta)^t e_{w,0},
\qquad
e_{b,t}=(1-2\eta)^t e_{b,0}.
```

For initialization w = b = 0,

```math
\boxed{L_t=18(1-4\eta)^{2t}+4(1-2\eta)^{2t}}.
```

Convergence of each nonzero-error mode requires both absolute multipliers to be strictly less than one:

```math
\lvert1-4\eta\rvert<1,
\qquad
\lvert1-2\eta\rvert<1.
```

Solving those inequalities yields the intersection

```math
\boxed{0<\eta<\frac12}.
```

At η = 0.5, the weight error has multiplier −1, causing oscillation instead of decay while the bias error is removed in one update.

### 4.2 Generalize to multivariable least squares

Include the intercept as the first design column:

```math
A=[\mathbf{1}\;\;X],
\qquad
\widehat{\mathbf{y}}=A\boldsymbol{\theta}.
```

Use the same MSE convention as Experiments 01 and 02 (no factor of one half):

```math
L(\boldsymbol{\theta})=\frac1n\lVert A\boldsymbol{\theta}-\mathbf{y}\rVert_2^2.
```

Expand the scalar product:

```math
L=\frac1n\left[
\boldsymbol{\theta}^TA^TA\boldsymbol{\theta}
-2\boldsymbol{\theta}^TA^T\mathbf{y}
+\mathbf{y}^T\mathbf{y}\right].
```

The quadratic term has symmetric coefficient matrix. Differentiating it gives twice the matrix times the vector:

```math
\begin{aligned}
\nabla_{\boldsymbol{\theta}}
(\boldsymbol{\theta}^TA^TA\boldsymbol{\theta})
&=2A^TA\boldsymbol{\theta},\\
\nabla_{\boldsymbol{\theta}}
(-2\boldsymbol{\theta}^TA^T\mathbf{y})
&=-2A^T\mathbf{y},\\
\nabla_{\boldsymbol{\theta}}(\mathbf{y}^T\mathbf{y})&=\mathbf{0}.
\end{aligned}
```

Therefore

```math
\boxed{\nabla L=\frac2n A^T(A\boldsymbol{\theta}-\mathbf{y})},
\qquad
\boxed{H=\frac2n A^TA}.
```

A least-squares minimizer satisfies

```math
A^TA\boldsymbol{\theta}_*=A^T\mathbf{y}.
```

For a full-column-rank design, the solution is unique. With rank deficiency, several parameter vectors can produce identical predictions; a pseudoinverse selects a minimum-norm solution, not a demonstration that all coefficients are identifiable.

### 4.3 Eigenmode recurrence

Let the full-rank symmetric positive-definite Hessian have decomposition

```math
H=Q\Lambda Q^T,\qquad Q^TQ=I,
\quad \Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_p).
```

Define the parameter error relative to the solution:

```math
\mathbf{e}_t=\boldsymbol{\theta}_t-\boldsymbol{\theta}_*.
```

Since the normal equations hold,

```math
\begin{aligned}
\nabla L(\boldsymbol{\theta}_t)
&=\frac2n A^T(A\boldsymbol{\theta}_t-\mathbf{y})\\
&=\frac2n A^TA(\boldsymbol{\theta}_t-\boldsymbol{\theta}_*)\\
&=H\mathbf{e}_t.
\end{aligned}
```

Substitute into the update:

```math
\mathbf{e}_{t+1}=(I-\eta H)\mathbf{e}_t.
```

Multiply by the transpose of the orthonormal eigenbasis and define modal coordinates:

```math
\mathbf{c}_t=Q^T\mathbf{e}_t.
```

Then

```math
\begin{aligned}
\mathbf{c}_{t+1}
&=Q^T(I-\eta Q\Lambda Q^T)\mathbf{e}_t\\
&=(I-\eta\Lambda)\mathbf{c}_t.
\end{aligned}
```

Each component evolves independently:

```math
c_{i,t}=(1-\eta\lambda_i)^t c_{i,0}.
```

Therefore, convergence from all initializations requires

```math
\boxed{\rho(I-\eta H)=\max_i\lvert1-\eta\lambda_i\rvert<1}.
```

For positive eigenvalues this is equivalent to

```math
\boxed{0<\eta<\frac{2}{\lambda_{\max}}}.
```

When the Hessian has zero eigenvalues, null-space components are not contracted. The loss may converge even though the parameter vector is not uniquely determined. That is why we restrict the minimax convergence derivation to full-column-rank designs.

### 4.4 How conditioning controls the convergence speed

Let

```math
\mu=\lambda_{\min}>0,\qquad M=\lambda_{\max},
\qquad\kappa=\frac{M}{\mu}.
```

The worst-case error multiplier is minimized by equalizing the two endpoint magnitudes (one positive, the other nonpositive):

```math
1-\eta\mu=-(1-\eta M).
```

Rearrange:

```math
\begin{aligned}
2&=\eta(M+\mu),\\
\boxed{\eta_*=\frac{2}{M+\mu}}.
\end{aligned}
```

The minimax spectral radius becomes

```math
\begin{aligned}
\rho_*&=1-\frac{2\mu}{M+\mu}\\
&=\frac{M-\mu}{M+\mu}\\
&=\boxed{\frac{\kappa-1}{\kappa+1}}.
\end{aligned}
```

A large condition number squeezes the allowable update along steep directions and leaves shallow directions slow. For a full-rank quadratic, κ = 1 implies all eigenvalues are identical and the minimax update removes every error mode in a single step mathematically. Floating-point residuals can remain.

### 4.5 Derive the bound on the loss, not just parameter error

The optimality condition makes the cross term vanish:

```math
\begin{aligned}
L(\boldsymbol{\theta}_*+\mathbf{e})-L(\boldsymbol{\theta}_*)
&=\frac1n\lVert A\mathbf{e}\rVert_2^2\\
&=\frac12\mathbf{e}^TH\mathbf{e}.
\end{aligned}
```

Use the eigenmode recurrence:

```math
\begin{aligned}
L_t-L_*&=\frac12\sum_i\lambda_i c_{i,t}^2\\
&=\frac12\sum_i\lambda_i(1-\eta\lambda_i)^{2t}c_{i,0}^2\\
&\le\rho^{2t}\frac12\sum_i\lambda_i c_{i,0}^2\\
&=\rho^{2t}(L_0-L_*).
\end{aligned}
```

Hence

```math
\boxed{\frac{L_t-L_*}{L_0-L_*}\le\rho^{2t}}
\quad\text{when }L_0>L_*.
```

The bridge datasets are exactly fitted in mathematical arithmetic, so their theoretical optimal loss is zero. The implementation compares final/initial MSE to this bound with a small roundoff allowance. It is an upper bound, not a prediction that the actual loss always equals the worst-case value. Components of the initial error in each direction matter.

### 4.6 Link the Hessian to Experiment 06's SVD

Write the thin SVD of A as

```math
A=U\Sigma V^T,\qquad U^TU=I,\quad V^TV=I.
```

Then

```math
\begin{aligned}
H&=\frac2n A^TA\\
&=\frac2n V\Sigma U^TU\Sigma V^T\\
&=V\left(\frac2n\Sigma^2\right)V^T.
\end{aligned}
```

The eigenvalues are exactly

```math
\boxed{\lambda_i(H)=\frac{2\sigma_i(A)^2}{n}}.
```

For full-column-rank A,

```math
\boxed{
\kappa_2(H)=
\frac{\lambda_{\max}}{\lambda_{\min}}=
\left(\frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}\right)^2.
}
```

This is why forming normal equations can worsen numerical conditioning. A direct SVD or a suitable stable least-squares factorization avoids unnecessary squaring of the condition number in a numerical solve.

### 4.7 Why standardization and whitening are not the same

Given a feature mean and positive standard deviations, standardization uses

```math
Z=(X-\mathbf{1}\boldsymbol{\mu}^T)D^{-1},
\qquad D=\mathrm{diag}(s_1,\ldots,s_d).
```

The columns have population variance one (when the scale uses population standard deviations), but may remain correlated. Whitening uses the inverse square root of the positive-definite population covariance:

```math
C_Z=\frac1n Z^TZ
=Q\Lambda Q^T,\qquad
W=C_Z^{-1/2}=Q\Lambda^{-1/2}Q^T.
```

Whitened coordinates are

```math
Z_w=ZW.
```

Their covariance becomes

```math
\begin{aligned}
\frac1n Z_w^TZ_w
&=W^TC_ZW\\
&=Q\Lambda^{-1/2}\Lambda\Lambda^{-1/2}Q^T=I.
\end{aligned}
```

If the intercept column is included and features are centered, its cross covariance with the feature columns is zero. The corresponding MSE Hessian becomes 2I.

Whitening needs nonzero spectrum or a specified regularization/rank truncation scheme. It is not always benign: small singular values can amplify noise, and coordinate transformations can change the meaning of penalties. All transforms here are invertible in these full-rank examples and the loss is unregularized.

### 4.8 New spectral bridge — measured findings

The bridge reuses Experiment 02's eight-observation designs and compares raw, standardized and whitened coordinates. It calculates the singular spectrum using the Experiment 06 thin SVD interface, obtains theoretical curvature, reexecutes 120 gradient updates using each representation's minimax constant rate, and verifies the loss bound.

| Geometry | Representation | Hessian κ | Minimax rate | Final / initial MSE | Worst-case bound |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Orthogonal | Raw | 10,000 | 0.009999 | 0.869331 | 0.953134 |
| Orthogonal | Standardized | 1 | 0.5 | 0 | 0 (roundoff) |
| Correlated | Raw | 103,490.64 | 0.00999990 | 0.881070 | 0.995373 |
| Correlated | Standardized | 39 | 0.5 | 3.827 × 10⁻⁷ | 4.505 × 10⁻⁶ |
| Correlated | Whitened | 1 | 0.5 | 1.702 × 10⁻³³ | 0 (roundoff) |

![Spectral conditioning and measured loss ratios](results/spectral_conditioning.png)

**Figure 1.** Standardization dramatically improves the geometry of orthogonal features but does not remove correlations. Whitening fixes the correlated covariance in this constructed positive-definite case. The right panel compares measured loss ratios with worst-case bounds; near-zero values are displayed at a common floor for a log axis. CSV values remain unmodified.

The different losses on the raw orthogonal and correlated data should not be interpreted as cross-dataset model superiority. Within a fixed geometry, the observations, true targets, zero initial predictions and number of updates are matched. The numerical rates differ because the Hessian spectra differ.

## 5. Logistic regression and backpropagation

### 5.1 Bernoulli likelihood and cross-entropy

For binary labels,

```math
z_i=\mathbf{a}_i^T\boldsymbol{\theta},
\qquad p_i=\sigma(z_i)=\frac1{1+\exp(-z_i)}.
```

Assuming observations are conditionally independent given the model, the Bernoulli likelihood is

```math
\mathcal{P}(\mathbf{y}\mid A,\boldsymbol{\theta})
=\prod_{i=1}^{n}p_i^{y_i}(1-p_i)^{1-y_i}.
```

Taking the negative average log likelihood gives BCE:

```math
L_{\mathrm{BCE}}=
-\frac1n\sum_{i=1}^{n}
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].
```

For numerical stability this can be written in logit space:

```math
\ell(z,y)=\log(1+\exp(z))-yz
=\log(1+\exp((1-2y)z))
\quad\text{for }y\in\{0,1\}.
```

The implementation evaluates the stable log-add-exponential expression rather than taking the logarithm of a rounded probability near zero or one.

### 5.2 Derive the gradient and Hessian

Differentiate the sigmoid:

```math
\begin{aligned}
\frac{d\sigma}{dz}
&=\frac{\exp(-z)}{(1+\exp(-z))^2}\\
&=\frac1{1+\exp(-z)}
\left(1-\frac1{1+\exp(-z)}\right)\\
&=\sigma(z)(1-\sigma(z)).
\end{aligned}
```

Differentiate the logit-space loss:

```math
\begin{aligned}
\frac{\partial\ell}{\partial z}
&=\frac{\exp(z)}{1+\exp(z)}-y\\
&=p-y.
\end{aligned}
```

Apply the chain rule with respect to the coefficient vector:

```math
\frac{\partial z_i}{\partial\theta_j}=a_{ij},
\qquad
\frac{\partial\ell_i}{\partial\theta_j}=(p_i-y_i)a_{ij}.
```

Stacking derivatives yields

```math
\boxed{\nabla L_{\mathrm{BCE}}=\frac1n A^T(\mathbf{p}-\mathbf{y})}.
```

Differentiate this vector:

```math
\frac{\partial p_i}{\partial\theta_j}
=p_i(1-p_i)a_{ij}.
```

Define the diagonal matrix

```math
R=\mathrm{diag}(p_1(1-p_1),\ldots,p_n(1-p_n)).
```

Thus

```math
\boxed{H_{\mathrm{BCE}}(\boldsymbol{\theta})=\frac1n A^TRA}.
```

Convexity follows because, for any vector v,

```math
\mathbf{v}^TH_{\mathrm{BCE}}\mathbf{v}
=\frac1n\sum_i p_i(1-p_i)(\mathbf{a}_i^T\mathbf{v})^2
\ge0.
```

### 5.3 Establish the sufficient global bound

For probabilities between zero and one,

```math
p(1-p)=\frac14-\left(p-\frac12\right)^2\le\frac14.
```

It follows as a quadratic-form bound that

```math
0\preceq H_{\mathrm{BCE}}(\boldsymbol{\theta})
\preceq\frac{1}{4n}A^TA.
```

Experiment 03 optionally adds ridge with coefficient α, excluding the intercept:

```math
L_{\alpha}=L_{\mathrm{BCE}}+\frac{\alpha}{2}\boldsymbol{\theta}^TP\boldsymbol{\theta},
\qquad P=\mathrm{diag}(0,1,\ldots,1).
```

Hence

```math
\nabla L_{\alpha}=\nabla L_{\mathrm{BCE}}+\alpha P\boldsymbol{\theta},
\qquad H_{\alpha}=H_{\mathrm{BCE}}+\alpha P.
```

A global upper bound is

```math
M_\alpha=
\lambda_{\max}\left(\frac{A^TA}{4n}+\alpha P\right).
```

Combine with the descent bound in section 3:

```math
\boxed{0<\eta<\frac{2}{M_\alpha}}
\quad\text{is sufficient for descent at nonstationary points}.
```

It does not say every larger rate will diverge, nor that the iterates must approach a finite solution when none exists.

### 5.4 New same-design curvature bridge

Unlike a misleading comparison of experiment-specific learning rates, the second bridge fixes the very same 24-row overlap design from Experiment 03. Compare unregularized MSE and BCE using its intercept-augmented design.

At zero parameters every logit is zero and every predicted probability equals one half:

```math
\boldsymbol{\theta}=\mathbf{0}\quad\Longrightarrow\quad
p_i=\tfrac12,\quad R=\tfrac14 I.
```

Substitute into the Hessians:

```math
H_{\mathrm{BCE}}(\mathbf{0})=\frac1{4n}A^TA,
\qquad
H_{\mathrm{MSE}}=\frac2n A^TA.
```

Therefore

```math
\boxed{H_{\mathrm{MSE}}=8H_{\mathrm{BCE}}(\mathbf{0})}.
```

This is an exact identity on the same design, given the specific MSE convention and no regularization. It is not a universal ratio at different logistic parameter values.

For the actual overlap data,

```math
\frac1n A^TA=
\begin{bmatrix}
1&0&0\\
0&1&1/6\\
0&1/6&1
\end{bmatrix}.
```

The feature block has eigenvalues 7/6 and 5/6, while the intercept eigenvalue is 1. The largest MSE Hessian eigenvalue is 7/3. The largest zero-parameter BCE eigenvalue is 7/24. Therefore

```math
\eta_{\mathrm{MSE,strict}}=\frac{2}{7/3}=\frac67,
\qquad
\eta_{\mathrm{BCE,sufficient}}=\frac{2}{7/24}=\frac{48}{7}.
```

Their numerical values are approximately 0.857143 and 6.857143. The reference logistic optimum is

```math
\boldsymbol{\theta}_*=
\begin{bmatrix}0\\\log 2\\\log 3\end{bmatrix}.
```

The bridge evaluates

```math
\boldsymbol{\theta}(c)=c\boldsymbol{\theta}_*,
\qquad c\in\{0,1,2,5,10\}.
```

| Parameter scale c | MSE maximum eigenvalue | BCE minimum eigenvalue | BCE maximum eigenvalue | BCE global upper bound |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2.333333 | 0.208333 | 0.291667 | 0.291667 |
| 1 | 2.333333 | 0.142857 | 0.200000 | 0.291667 |
| 2 | 2.333333 | 0.030679 | 0.177515 | 0.291667 |
| 5 | 2.333333 | 1.500 × 10⁻⁴ | 0.085686 | 0.291667 |
| 10 | 2.333333 | 1.929 × 10⁻⁸ | 0.013963 | 0.291667 |

![Same-design MSE and BCE curvature](results/shared_design_curvature.png)

**Figure 2.** MSE curvature is parameter-independent; BCE curvature depends on the predicted probabilities. The global bound holds at all tested parameter scales. The small eigenvalue at large parameters illustrates saturation-related flat directions but does not independently establish convergence behavior.

### 5.5 Recorded logistic regression observations

| Run | Rate | Ridge | Final objective | Training accuracy | Loss increases |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Overlap slow | 0.1 | 0 | 0.519795 | 75% | 0 |
| Overlap base | 1 | 0 | 0.519656 | 75% | 0 |
| Overlap safe | 6 | 0 | 0.519656 | 75% | 0 |
| Overlap aggressive | 20 | 0 | 0.556750 | 66.67% | 150 |
| Overlap ridge | 1 | 0.1 | 0.572528 | 75% | 0 |
| Separable unregularized | 1 | 0 | 0.005036 | 100% | 0 |
| Separable ridge | 1 | 0.1 | 0.311767 | 100% | 0 |

Ridge adds a nonnegative penalty, so its numerical objective is not directly interchangeable with unregularized BCE. On separable data, a separating direction multiplied by a positive scale makes correct-class probabilities approach one and unregularized BCE approach zero, but no finite logit equals perfect probability. In the earlier controlled run unregularized weight norm reached approximately 5.289, versus 1.634 with ridge. These are finite-run observations, not a proof of generalization.

### 5.6 From logistic regression to a two-layer network

Neural-network training in Experiment 04 uses an analogous output BCE. Let a mini dataset have input matrix X, hidden width h and a single output:

```math
Z_1=XW_1+\mathbf{1}b_1,\qquad H_1=\phi(Z_1),
```

```math
Z_2=H_1W_2+\mathbf{1}b_2,\qquad P=\sigma(Z_2).
```

Shapes:

```math
W_1\in\mathbb{R}^{d\times h},\quad
b_1\in\mathbb{R}^{1\times h},\quad
W_2\in\mathbb{R}^{h\times1},\quad
b_2\in\mathbb{R}^{1\times1}.
```

The output derivative already derived for logistic regression gives

```math
\Delta_2=\frac{P-Y}{n}.
```

To differentiate W₂, expand one output logit:

```math
(Z_2)_i=\sum_{j=1}^{h}(H_1)_{ij}(W_2)_{j1}+(b_2)_{11}.
```

Hence

```math
\frac{\partial L}{\partial(W_2)_{j1}}
=\sum_i(\Delta_2)_i(H_1)_{ij}.
```

In matrix notation,

```math
\boxed{\nabla_{W_2}L=H_1^T\Delta_2},
\qquad
\boxed{\nabla_{b_2}L=\mathbf{1}^T\Delta_2}.
```

The gradient with respect to hidden activations is

```math
\nabla_{H_1}L=\Delta_2W_2^T.
```

Since the activation is applied element-wise, the next chain rule uses element-wise multiplication, denoted by the Hadamard product:

```math
\boxed{\Delta_1=
(\Delta_2W_2^T)\odot\phi'(Z_1)}.
```

Thus the first-layer gradients are

```math
\boxed{\nabla_{W_1}L=X^T\Delta_1},
\qquad
\boxed{\nabla_{b_1}L=\mathbf{1}^T\Delta_1}.
```

The activation derivatives are

```math
\phi'(z)=
\begin{cases}
1-\tanh^2(z), & \phi=\tanh,\\
\sigma(z)(1-\sigma(z)), & \phi=\sigma,\\
1, & \phi=\text{identity}.
\end{cases}
```

Repeated chain rule factors can attenuate or amplify gradients in deeper models. A bound on a layer's multiplication is given by its matrix spectral norm:

```math
\lVert W\mathbf{v}\rVert_2\le\sigma_{\max}(W)\lVert\mathbf{v}\rVert_2.
```

For a chain of local Jacobians,

```math
\lVert J_LJ_{L-1}\cdots J_1\rVert_2
\le \prod_{\ell=1}^{L}\lVert J_\ell\rVert_2.
```

This links derivative flow to singular values, but the small two-layer study does not establish the behavior of deep transformer networks. A product upper bound alone cannot prove every direction shrinks.

### 5.7 Why a correct gradient is not sufficient

With identity activation the network is only an affine map followed by a sigmoid:

```math
\begin{aligned}
Z_2&=(XW_1+\mathbf{1}b_1)W_2+\mathbf{1}b_2\\
&=X(W_1W_2)+\mathbf{1}(b_1W_2+b_2).
\end{aligned}
```

It cannot represent the XOR classification boundary. When both hidden weights and output weights start at zero, the hidden error is also zero because it contains W₂. In the balanced zero-initialized case all gradients vanish.

For saturation, the tanh derivative can be tiny even when the network is correctly implemented. The observed earlier fixed initialization had initial mean hidden derivative about 0.6913; the saturated configuration had about 0.03225. However the saturated configuration reached perfect training accuracy in two epochs in this tiny controlled example. It began with a different hidden representation. Smaller gradients therefore do **not** imply a universally slower route to a chosen accuracy.

| Run | Final BCE | Training accuracy | First perfect epoch |
| :--- | ---: | ---: | ---: |
| XOR tanh, fixed | 0.002176 | 100% | 13 |
| XOR tanh, slow rate | 0.183901 | 100% | 243 |
| XOR sigmoid, fixed | 0.016544 | 100% | 114 |
| XOR identity, fixed | 0.693147 | 50% | — |
| XOR tanh, zero | 0.693147 | 50% | — |
| XOR tanh, saturated | 0.006018 | 100% | 2 |
| Linear identity, fixed | 0.000127 | 100% | 1 |

Identity activation succeeds on the linear positive control; that rules out the simplistic interpretation that identity activation always fails. Both model capacity and initialization matter. These observations are descriptive, with one deterministic configuration per case rather than many independent seeds.

## 6. Gradient reliability and numerical precision

### 6.1 Derive the central-difference estimator

Expand a differentiable scalar function sufficiently smoothly around x:

```math
\begin{aligned}
f(x+h)&=f(x)+hf'(x)+\frac{h^2}{2}f''(x)
+\frac{h^3}{6}f'''(x)+O(h^4),\\
f(x-h)&=f(x)-hf'(x)+\frac{h^2}{2}f''(x)
-\frac{h^3}{6}f'''(x)+O(h^4).
\end{aligned}
```

Subtract, then divide by 2h:

```math
\frac{f(x+h)-f(x-h)}{2h}
=f'(x)+\frac{h^2}{6}f'''(x)+O(h^3).
```

With sufficiently smooth higher derivatives the remainder improves to O(h⁴). In either case the leading error is second order. Forward difference is only first order:

```math
\frac{f(x+h)-f(x)}{h}
=f'(x)+\frac h2 f''(x)+O(h^2).
```

For the central difference notation D(h), if an even-power expansion applies,

```math
D(h)=f'(x)+ch^2+O(h^4),
\qquad D(h/2)=f'(x)+\frac{ch^2}{4}+O(h^4).
```

Multiply the second by four and subtract the first:

```math
\boxed{D_R(h)=\frac{4D(h/2)-D(h)}{3}=f'(x)+O(h^4)}.
```

This is Richardson extrapolation, which trades more evaluations for cancellation of the leading truncation term. It does not eliminate roundoff or guarantee improvement for all h.

### 6.2 Numerical error is a trade-off

A simple error model for the central formula is

```math
E(h)\approx C_1 h^2+C_2\frac{\varepsilon}{h},
```

where ε represents the floating-point scale and constants depend on the function and the implementation. Differentiate with respect to positive h:

```math
\frac{dE}{dh}\approx 2C_1h-\frac{C_2\varepsilon}{h^2}.
```

For positive constants, setting the derivative to zero gives the rough balance

```math
\boxed{h_{\mathrm{optimal}}\approx
\left(\frac{C_2\varepsilon}{2C_1}\right)^{1/3}}.
```

The estimate is not universally optimal. For quadratic functions the central truncation error can vanish algebraically. When x+h rounds to x, differences become uninformative; Experiment 05 marks such invalid steps explicitly.

Representative earlier best observed step sizes for the exponential function:

| Precision | Method | Best h on sweep | Minimum absolute error |
| :--- | :--- | ---: | ---: |
| float64 | Forward | 10⁻⁸ | 1.266 × 10⁻⁸ |
| float64 | Central | 10⁻⁶ | 4.360 × 10⁻¹² |
| float64 | Richardson | 10⁻³ | 3.033 × 10⁻¹³ |
| float32 | Forward | 10⁻³ | 8.843 × 10⁻⁴ |
| float32 | Central | 10⁻² | 3.792 × 10⁻⁵ |
| float32 | Richardson | 10⁻¹ | 2.161 × 10⁻⁶ |

The optimal observed h changes with precision and stencil. They were selected from a finite grid rather than optimized continuously.

### 6.3 Numerical gradients and directional checks

For a parameter vector and basis vector eⱼ,

```math
g_j^{\mathrm{num}}\approx
\frac{L(\boldsymbol{\theta}+h\mathbf{e}_j)
-L(\boldsymbol{\theta}-h\mathbf{e}_j)}{2h}.
```

Instead of checking coordinates, a unit vector v gives a directional derivative:

```math
\frac{L(\boldsymbol{\theta}+h\mathbf{v})-
L(\boldsymbol{\theta}-h\mathbf{v})}{2h}
\approx\nabla L(\boldsymbol{\theta})^T\mathbf{v}.
```

A full coordinate check needs 2p objective evaluations for p parameters; one central directional check needs two. Directional checks are useful for broad diagnostics but a wrong gradient orthogonal to all chosen directions can escape detection. Finite coordinate tests at individual probes cannot prove gradient correctness everywhere either.

### 6.4 Mixed tolerances

An absolute error alone can be misleading across numerical scales. Experiment 05 defines

```math
\delta_i=\lvert g_i^{\mathrm{analytical}}-g_i^{\mathrm{numerical}}\rvert,
```

```math
T_i=\mathrm{atol}+\mathrm{rtol}
\max\left(\lvert g_i^{\mathrm{analytical}}\rvert,
\lvert g_i^{\mathrm{numerical}}\rvert\right),
```

```math
\boxed{r_i=\frac{\delta_i}{T_i}}.
```

A component passes when its tolerance ratio is at most one. The audit uses absolute tolerance 10⁻⁷ and relative tolerance 10⁻⁵ in Experiment 05's diagnostic. The Experiment 07 source replay audit has its own named tolerance convention (see section 8); these should not be confused.

The earlier controlled audit used analytical gradients from the actual first four experiment implementations. Two probes per model, across five objectives, gave ten correct audits. Three deliberate fault types were applied: one sign flip, a scaling mismatch and one zeroed component.

| Candidate | Accepted | Rejected |
| :--- | ---: | ---: |
| Correct | 10 | 0 |
| Sign flip | 0 | 10 |
| Scaling mismatch | 0 | 10 |
| Zero component | 0 | 10 |

Thus 30/30 deliberately corrupted candidates were detected at those probes. The 120 directional comparisons in the reference also included 30 correct and 90 faulty directions, all classified as expected. These are deliberately constructed cases, not an estimate of fault-detection rate for arbitrary real models.

### 6.5 Validate direction without claiming global convergence

For the actual initial XOR tanh model, evaluate a small step along the unit gradient:

```math
\mathbf{v}=\frac{\nabla L}{\lVert\nabla L\rVert_2}.
```

A displacement −h v predicts

```math
\Delta L_{\mathrm{pred}}=-h\lVert\nabla L\rVert_2.
```

The measured remainder is

```math
R(h)=L(\boldsymbol{\theta}-h\mathbf{v})-L(\boldsymbol{\theta})
+h\lVert\nabla L\rVert_2.
```

Under twice differentiable local curvature it scales as O(h²). In the earlier descent study:

| h | Predicted loss change | Actual loss change | Remainder |
| ---: | ---: | ---: | ---: |
| 0.1 | −0.0162922 | −0.0152708 | 1.021 × 10⁻³ |
| 0.01 | −0.00162922 | −0.00161907 | 1.014 × 10⁻⁵ |
| 0.001 | −0.000162922 | −0.000162821 | 1.014 × 10⁻⁷ |
| 0.0001 | −0.0000162922 | −0.0000162912 | 1.014 × 10⁻⁹ |

A tenfold smaller h produced approximately a hundredfold smaller remainder in the shown range, consistent with second-order behavior. The opposite direction increased the objective at these steps. This validates local derivatives but not global optimization, loss landscape topology or all initialization choices.

![Gradient descent stability and injected-gradient audit outcomes](results/stability_and_gradient_audits.png)

**Figure 3.** Experiment 01 shows a strict boundary at η = 0.5 and divergence above it for its chosen initial error. The right panel shows the finite controlled diagnostic outcomes of Experiment 05; it is not a statistical classifier evaluation.

## 7. SVD, PCA and predictive relevance

### 7.1 Optimal low-rank input reconstruction

Given a matrix with thin SVD,

```math
A=U\Sigma V^T=\sum_{j=1}^{q}\sigma_j\mathbf{u}_j\mathbf{v}_j^T,
\qquad\sigma_1\ge\cdots\ge\sigma_q\ge0.
```

Retain the first k modes:

```math
\boxed{A_k=U_k\Sigma_kV_k^T}.
```

The residual is the sum of omitted modes. Orthogonality of singular outer products follows from

```math
\begin{aligned}
\left\langle\mathbf{u}_i\mathbf{v}_i^T,
\mathbf{u}_j\mathbf{v}_j^T\right\rangle_F
&=(\mathbf{u}_i^T\mathbf{u}_j)(\mathbf{v}_i^T\mathbf{v}_j)\\
&=\begin{cases}1&i=j,\\0&i\ne j.\end{cases}
\end{aligned}
```

Cross terms cancel, so

```math
\boxed{\lVert A-A_k\rVert_F^2=\sum_{j=k+1}^{q}\sigma_j^2}.
```

By the Eckart–Young–Mirsky theorem, no matrix of rank at most k has a lower Frobenius residual. The full proof from the projection argument is provided in [Experiment 06, section 4](../exp06_svd_and_dimensionality_reduction/README.md#4-optimal-low-rank-approximation).

The retained squared input energy is

```math
E_k=\frac{\sum_{j=1}^{k}\sigma_j^2}{\sum_{j=1}^{q}\sigma_j^2},
\qquad
\frac{\lVert A-A_k\rVert_F^2}{\lVert A\rVert_F^2}=1-E_k.
```

For the earlier synthetic 32 × 40 image, rank-four retained 99.7769% of the energy with pixel RMSE approximately 0.023323. For rank k, factor storage is

```math
S(k)=k(m+n+1),\qquad R(k)=\frac{mn}{k(m+n+1)}.
```

At k = 4, R = 1280/292 ≈ 4.3836. At k = 32, factors occupy 2336 scalars, more than the original 1280. This is theoretical storage, not serialized bytes or inference speed.

### 7.2 PCA maximizes variance, not predictive accuracy

Center the data:

```math
Z=X-\mathbf{1}\boldsymbol{\mu}^T,\qquad
C=\frac1{n-1}Z^TZ.
```

PCA seeks a unit direction that maximizes projected variance:

```math
\max_{\mathbf{v}^T\mathbf{v}=1}\mathbf{v}^TC\mathbf{v}.
```

The Lagrangian is

```math
\mathcal{L}(\mathbf{v},\lambda)
=\mathbf{v}^TC\mathbf{v}-\lambda(\mathbf{v}^T\mathbf{v}-1).
```

For symmetric C, the coordinate derivative is

```math
\frac{\partial}{\partial v_j}(\mathbf{v}^TC\mathbf{v})
=\sum_i C_{ji}v_i+\sum_i C_{ij}v_i
=2(C\mathbf{v})_j.
```

The stationarity condition becomes

```math
2C\mathbf{v}-2\lambda\mathbf{v}=\mathbf0
\quad\Longrightarrow\quad
\boxed{C\mathbf{v}=\lambda\mathbf{v}}.
```

By the spectral theorem,

```math
\mathbf{v}^TC\mathbf{v}
=\sum_j\lambda_j c_j^2\le\lambda_{\max}\sum_j c_j^2=\lambda_{\max}.
```

The maximizing eigenvector is the first PC. Applying the same argument with orthogonality to previous directions gives the rest. If Z = UΣVᵀ, the sample covariance satisfies

```math
C=V\left(\frac{\Sigma^2}{n-1}\right)V^T.
```

Consequently the explained input variance ratio equals retained squared singular energy. No target y enters this optimization. Therefore a high value cannot by itself guarantee target predictability.

### 7.3 New prediction bridge — reuse actual Experiment 02 features

The earlier orthogonal dataset has eight observations and three centered orthogonal design columns. Let u, v and z be balanced sign vectors of length eight with pairwise zero inner products and squared norm eight:

```math
X=[\mathbf{u},\;10\mathbf{v},\;0.1\mathbf{z}].
```

Then

```math
\frac1n X^TX=
\begin{bmatrix}
1&0&0\\
0&100&0\\
0&0&0.01
\end{bmatrix}.
```

The sample covariance multiplies this by n/(n−1), leaving its eigenvectors and ratios unchanged. The descending population variances are 100, 1 and 0.01, so the first two PCs capture

```math
E_2=\frac{100+1}{100+1+0.01}
=\frac{101}{101.01}
\approx0.9999009999.
```

As a percentage,

```math
\boxed{E_2\approx99.9901\%}.
```

Construct two targets on the very same X:

```math
\begin{aligned}
\mathbf{y}_{\mathrm{original}}&=
1.5\mathbf{1}+2\mathbf{u}-8\mathbf{v}+0.5\mathbf{z},\\
\mathbf{y}_{\mathrm{low}}&=10X_{:,3}=\mathbf{z}.
\end{aligned}
```

The first target is the earlier Experiment 02 regression target. The second deliberately depends exclusively on the smallest-variance input direction; it is a constructed counterexample, not a claim that this target is realistic.

### 7.4 Derive the principal-component regression prediction

The retained principal score matrix is

```math
T_k=XV_k=U_k\Sigma_k.
```

Center the target and solve least squares in score space:

```math
\widetilde{\mathbf{y}}=\mathbf{y}-\overline y\mathbf{1},
\qquad
\widehat{\boldsymbol{\gamma}}
=\arg\min_{\boldsymbol{\gamma}}\lVert T_k\boldsymbol{\gamma}-\widetilde{\mathbf{y}}\rVert_2^2.
```

Because the retained columns have positive singular values and are mutually orthogonal,

```math
T_k^TT_k=\Sigma_k^2,
\qquad
T_k^T\widetilde{\mathbf{y}}=\Sigma_kU_k^T\widetilde{\mathbf{y}}.
```

Solving gives

```math
\widehat{\boldsymbol{\gamma}}
=\Sigma_k^{-1}U_k^T\widetilde{\mathbf{y}}.
```

Substitute back:

```math
\begin{aligned}
\widehat{\mathbf{y}}
&=\overline y\mathbf{1}+T_k\widehat{\boldsymbol{\gamma}}\\
&=\overline y\mathbf{1}+U_k\Sigma_k\Sigma_k^{-1}U_k^T\widetilde{\mathbf{y}}\\
&=\boxed{\overline y\mathbf{1}+U_kU_k^T\widetilde{\mathbf{y}}}.
\end{aligned}
```

The implementation compares an independent score-space least-squares solve with this projection. At rank zero, the prediction is just the mean.

Define the mean-only baseline MSE and training R²:

```math
L_0=\frac1n\lVert\mathbf{y}-\overline y\mathbf{1}\rVert_2^2,
\qquad
L_k=\frac1n\lVert\mathbf{y}-\widehat{\mathbf{y}}\rVert_2^2,
```

```math
\boxed{R^2_k=1-\frac{L_k}{L_0}}
\quad\text{for }L_0>0.
```

### 7.5 Work through the counterexample by hand

For the original target, centering removes 1.5. Orthogonality makes the mean-only squared error equal the sum of squared amplitudes:

```math
L_0=2^2+(-8)^2+0.5^2=68.25.
```

The first PC corresponds to v and removes its −8 contribution. The remaining error is

```math
L_1=2^2+0.5^2=4.25.
```

The first two PCs retain v and u:

```math
L_2=0.5^2=0.25,\qquad
R^2_2=1-\frac{0.25}{68.25}\approx0.996337.
```

For the low-variance target, y = z has zero mean and is orthogonal to the first two PCs. Therefore

```math
U_2^T\mathbf{y}_{\mathrm{low}}=\mathbf{0},
\qquad \widehat{\mathbf{y}}_{\mathrm{low},2}=\mathbf{0}.
```

Its mean-only error equals one, and the two-component error is still one:

```math
L_0=L_2=1,\qquad
\boxed{R^2_2=1-\frac11=0}.
```

The same rank-two input approximation therefore captures 99.9901% of variance, while completely failing to explain this constructed target. At rank three, the previously discarded feature is restored and both targets can be fitted exactly in arithmetic (numerical residuals are near zero).

### 7.6 Measured prediction bridge results

| Rank | Input variance retained | Original target MSE | Original R² | Low-variance target MSE | Low-variance target R² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 68.25 | 0% | 1 | 0% |
| 1 | 99.0001% | 4.25 | 93.7729% | 1 | 0% |
| 2 | 99.9901% | 0.25 | 99.6337% | 1 | 0% |
| 3 | 100% | 3.944 × 10⁻³¹ | 100% | 2.465 × 10⁻³² | 100% |

![Input explained variance versus supervised fit](results/variance_vs_prediction.png)

**Figure 4.** Both targets use identical features, PCA directions and component counts. A variance threshold that appears excellent for reconstruction is insufficient for the deliberately constructed low-variance target. The right panel shows error normalized by each target's own mean-only baseline rather than comparing their raw MSE scales.

This is a controlled mathematical demonstration of the limitations of unsupervised dimensionality reduction for downstream tasks. It is not an original theorem, a real-world predictive benchmark, or a model-compression deployment result.

### 7.7 Implications for model compression and AI research

The lesson extends conceptually to a matrix of learned weights: minimizing Frobenius reconstruction error constrains a matrix approximation, not necessarily the performance of the entire downstream computation. A perturbation can align with task-relevant directions. A rigorous future study should measure downstream quality and actual efficiency at the same rank and evaluation protocol.

For a linear map with perturbation ΔW, the output perturbation for input x satisfies

```math
\lVert\Delta W\mathbf{x}\rVert_2
\le\lVert\Delta W\rVert_2\lVert\mathbf{x}\rVert_2.
```

This supplies a local linear operator bound, but nonlinear activations, residual connections, normalization and downstream task metrics require further analysis. Low-rank adaptation is also distinct from post hoc SVD truncation: it parameterizes a learned update as a product of small factors rather than simply preserving the dominant modes of an existing weight matrix.

## 8. Verification and reproducibility

### 8.1 Separate evidence categories

**Source audit.** Experiment 07 consumes 27 CSVs, recorded with a SHA-256 digest and row count in [source_manifest.csv](results/source_manifest.csv). The files are read-only. Hashes document which bytes were analyzed; they are not a signature of authorship or correctness. Correct numerical results can have different hashes across operating systems (line endings, numerical formatting or roundoff).

**Reexecutions and mathematical checks.** The audit checks expected run counts and update indices; replays earlier gradient descent, recomputes neural network forward loss and updates, checks derivatives and thresholds, verifies singular-value tails and PCA ratios. Some operations reuse earlier implementations, and some use independent identities or alternative factorizations. These complementary checks detect inconsistencies but are not independent end-to-end reproduction by a separate researcher.

**New bridge experiments.** The three controlled experiments actually execute in Python. Their rows are generated, not copied from earlier summary prose.

### 8.2 Comparison metric

For a numerical scalar a and reference b, the general Experiment 07 tolerance is

```math
T=\varepsilon_a+\varepsilon_r\lvert b\rvert,
\qquad
r=\frac{\lvert a-b\rvert}{T}.
```

The group passes exactly when

```math
\boxed{\max_{i\in\text{group}}r_i\le1}.
```

The default absolute and relative tolerances in this audit are each 10⁻⁸. Specific comparisons use documented exceptions: legacy Exp01 bias uses 10⁻⁶ absolute tolerance, derivative comparisons use 10⁻⁷, and threshold-ratio comparisons use appropriate scaled tolerances. Boolean and count checks use 0.5 absolute tolerance on integer values (so equality is required). The CSV records exact per-group tolerances. Experiment 04's existing near-zero logit tie convention is retained when replaying predictions.

**Cross-platform trajectory verification.** Experiment 03 includes an intentionally aggressive learning rate of 20, above the sufficient global bound of approximately 6.857143 on the overlap design. A full replay from zero may amplify floating-point roundoff differently across numerical libraries. For rates at or above the sufficient bound, the audit instead checks the zero initialization and every recorded gradient update:

```math
\widehat{\boldsymbol{\theta}}_0 = \mathbf{0},
\qquad
\widehat{\boldsymbol{\theta}}_{t+1}
=
\boldsymbol{\theta}_t-\eta\nabla L(\boldsymbol{\theta}_t).
```

The predicted next state is compared with the recorded next state using the same absolute and relative tolerances of 10⁻⁸. All 603 parameter comparisons (three initial parameters and 200 updates of three parameters) are preserved. Below the sufficient bound, the audit retains the original full replay. Recorded objectives, probabilities, labels, accuracy, and curvature bounds are still checked separately for every run. Local recurrence verification establishes consistency of the recorded updates, not identical long-horizon trajectories on all platforms; the sufficient bound is not an exact instability threshold.

Counts are arithmetic comparisons, not independent observations, and one group may compare many trajectory parameters. If a file is missing, malformed, has an unexpected count, or a numerical check fails, the execution must fail rather than display a misleading PASS.

### 8.3 Recorded audit coverage

| Study | Grouped numerical checks |
| :--- | ---: |
| Experiment 01 | 32 |
| Experiment 02 | 50 |
| Experiment 03 | 76 |
| Experiment 04 | 42 |
| Experiment 05 | 140 |
| Experiment 06 | 80 |
| New bridges | 30 |
| **Total** | **450** |

The recorded reference run passed all 450 groups, totaling 83,614 scalar or Boolean comparisons. The 36 test cases include file parsing, invalid inputs, deliberate data corruption, source output guards, the bridge equations and an integration run. The combined seven-experiment test collection contains **189 Python tests**.

Execute the full suite from the repository root:

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
~~~

For independent review, rerun the six source runners followed by the comparative audit with --source-layout verification. The continuous integration workflow executes all six source runners into ci-results/ and passes --source-layout flat to Experiment 07, verifying fresh evidence instead of only checking committed snapshots.

### 8.4 How to verify each new output file

| File | Meaning | What to check |
| :--- | :--- | :--- |
| [study_inventory.csv](results/study_inventory.csv) | Six study descriptions and non-equivalent metric units | 6 rows |
| [source_manifest.csv](results/source_manifest.csv) | Source filename, row count and SHA-256 digest | 27 input files |
| [audit_checks.csv](results/audit_checks.csv) | Group, count, errors, tolerance and Boolean pass | 450 rows; all True |
| [spectral_bridge.csv](results/spectral_bridge.csv) | Spectral geometry and 120-update loss ratios | 5 rows; bound holds |
| [curvature_bridge.csv](results/curvature_bridge.csv) | Same-design MSE/BCE eigenvalues at five scales | 5 rows; ratio eight at zero |
| [rank_prediction_bridge.csv](results/rank_prediction_bridge.csv) | Explained variance, training MSE and R² | 8 rows; rank-two counterexample |
| [dashboard_data.json](results/dashboard_data.json) | Recorded snapshot for dashboard | Counts and measured values match |
| [run_metadata.json](results/run_metadata.json) | Configuration, counts and group coverage | 450/450 groups |
| [test_report.txt](results/test_report.txt) | Recorded unit-test run | 36 tests, OK |
| [spectral_conditioning.png](results/spectral_conditioning.png) | Condition and loss-ratio evidence | Stable within fixed designs |
| [shared_design_curvature.png](results/shared_design_curvature.png) | Fixed versus varying Hessian eigenvalues | BCE always below global upper |
| [stability_and_gradient_audits.png](results/stability_and_gradient_audits.png) | Earlier boundary and controlled faults | Correct accepted, injected rejected |
| [variance_vs_prediction.png](results/variance_vs_prediction.png) | Input variance versus target fit | Rank-two distinction visible |

To compare local results, inspect the CSV values rather than requiring byte-identical charts or signed eigenvectors. All scientific notation in human-readable documentation uses textbook powers of ten; the CSV preserves full numerical precision.

### 8.5 Failure diagnosis

- **Missing evidence:** confirm all six completed folders are present; confirm the correct source layout and root.
- **Row count mismatch:** regenerate the source experiment using its default number of updates, not a custom smaller run.
- **One failed numeric group:** inspect its max_tolerance_ratio, actual tolerance and group name. Trace to its source study and do not inflate tolerance without justified numerical error analysis.
- **Dashboard snapshot mismatch:** regenerate the optional snapshot from the desired reference data (see section 9), review changes and rerun the JavaScript test.
- **Math displays as raw LaTeX:** use the committed Markdown file in GitHub's rendered view or a math-capable Markdown preview. The report uses native fenced math, without a separate alternate README.
- **Pages 404:** verify Experiment 07 exists in the configured publishing branch and docs folder, and that deployment has completed.

## 9. Interactive laboratory

Open the [public laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp07_comparative_research_report/) after GitHub Pages deploys the corresponding branch, or open [the local HTML](../../docs/exp07_comparative_research_report/index.html) directly. The neighboring dashboard_data.js supplies a generated recorded-data snapshot without a server or fetch request.

The interface distinguishes recorded data and live calculations. It includes:

1. **Evidence overview:** source files, audit groups, scalar comparisons and links to all six earlier labs.
2. **Spectral conditioning:** choose a recorded design, vary learning rate as a fraction of the exact boundary, select an update count, inspect the independent worst-case loss bound.
3. **Shared-design curvature:** choose an integer parameter scale from 0 through 10; observe live BCE eigenvalues through the independent JavaScript symmetric Jacobi eigensolver.
4. **Variance and prediction:** switch between two targets, choose rank 0–3 and inspect theoretical MSE and R² under the constructed orthogonal design.
5. **Recorded controls:** compare relevant within-study source rows for gradient descent, logistic regression, backpropagation, gradient faults, image reconstruction and PCA.
6. **Reset:** restore the default controls.

The Node test runs the actual HTML JavaScript using a simulated DOM and checks the JS snapshot against the committed JSON. It verifies 59 scalar comparisons with the generated Python bridge results (10 spectral, 25 curvature and 24 rank-prediction), event handlers, controls, reset and textbook scientific notation. This is a logic test, not a screenshot-driven full browser inspection.

To generate a new snapshot for inspection without changing committed docs:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.visualize --evidence-dir local_runs/exp07_comparative_research_report/verification --output-dir local_runs/exp07_comparative_research_report/verification --dashboard-js local_runs/exp07_comparative_research_report/verification/dashboard_data.js
~~~

The public lab reads the **committed** reference snapshot, not this local file automatically. A maintainer who intentionally updates the reference must regenerate both the reference JSON and matching docs snapshot, review their contents, rerun all tests, and commit the change. Avoid publishing local or sensitive data.

## 10. Comparative findings and limitations

### 10.1 Findings supported by the controlled evidence

| Finding | Evidence and interpretation | What it does not establish |
| :--- | :--- | :--- |
| Stable does not mean fast | Quadratic spectral radius close to one yields slow worst-case contraction | Universal optimal learning rate |
| Scaling changes coordinate geometry | Orthogonal standardization and correlated whitening improve Hessian condition | Universal superiority of whitening or better test performance |
| Curvature depends on loss | On the same design, MSE has eight times zero-logit BCE curvature; BCE changes away from zero | All BCE or neural objectives share this exact ratio |
| Appropriate model class matters | XOR identity fails; linear identity succeeds | All nonlinear networks learn XOR at every initialization |
| Correct gradients can be insufficient | Zero initialization stalls; fault audit passes correct derivatives | Global convergence or optimum quality guaranteed |
| Finite-difference step must be chosen carefully | Precision-dependent minima; truncation/roundoff balance | One h suitable for all models |
| Optimal input approximation is not optimal prediction | Rank two captures 99.9901% variance but zero R² for constructed low-variance target | PCA always harms prediction |
| Compression and efficiency are distinct | Rank factors can exceed dense scalar storage | Actual latency, VRAM or serialization benefit |

### 10.2 Threats to validity

- **Internal validity:** deterministic synthetic inputs isolate effects but simplify real data. The bridge controls use known generating parameters and exact targets.
- **External validity:** none of these studies establishes performance on large datasets, pretrained transformers, production workloads or unseen observations.
- **Construct validity:** explained variance is not label information; scalar-storage counts are not bytes; test count is not model quality.
- **Numerical validity:** finite precision, especially near singularity, matters. Near-zero values should not be overinterpreted. A stable sign/subspace measure can be more meaningful than matching arbitrary singular-vector signs.
- **Statistical validity:** there are no repeated random trials, confidence intervals or population estimates in this fixed deterministic synthesis. Counting numerical assertions does not create sample size.
- **Reproducibility:** the aggregate verifies known files, formulas and controlled configurations; independent human reproductions are encouraged. Some replay checks invoke the original algorithm and therefore cannot expose every shared implementation defect.
- **Research integrity:** all six studies concern established mathematics. The new bridges are original implementations of controlled demonstrations, not new theoretical results.

An explicitly negative finding can be valuable: high input variance is insufficient to guarantee retention of a weak supervised signal. It motivates more meaningful downstream evaluation.

### 10.3 Research workflow derived from the project

1. State a mathematical hypothesis and assumptions before running an experiment.
2. Select a matched baseline; keep objective, data, initialization and budget fixed where appropriate.
3. Derive a testable theoretical relation or bound.
4. Implement with readable code and independent references.
5. Record raw evidence, environment, tolerances and configuration.
6. Include edge cases, failures and counterexamples.
7. Interpret only the metrics actually measured; avoid overstating generalization.
8. Publish reproducible evidence and encourage others to challenge findings.

## 11. Repository layout

~~~text
experiments/exp07_comparative_research_report/
├── README.md
├── __init__.py
├── comparative_research_report.py
├── visualize.py
├── research/
│   ├── CODE_WALKTHROUGH.md
│   ├── RESEARCH_LOG.md
│   └── VERIFICATION.md
├── tests/
│   ├── __init__.py
│   ├── test_comparative_research_report.py
│   └── browser_logic_test.js
└── results/
    ├── study_inventory.csv
    ├── source_manifest.csv
    ├── audit_checks.csv
    ├── spectral_bridge.csv
    ├── curvature_bridge.csv
    ├── rank_prediction_bridge.csv
    ├── dashboard_data.json
    ├── run_metadata.json
    ├── test_report.txt
    ├── spectral_conditioning.png
    ├── shared_design_curvature.png
    ├── stability_and_gradient_audits.png
    └── variance_vs_prediction.png
docs/exp07_comparative_research_report/
├── index.html
└── dashboard_data.js
~~~

Further reading: [Code walkthrough](research/CODE_WALKTHROUGH.md) · [Research log](research/RESEARCH_LOG.md) · [Verification protocol](research/VERIFICATION.md).

## 12. Next research directions

The seven-experiment foundation series is now complete. The following directions are proposed future studies, not completed experiments or publication claims.

| Planned direction | Research question | Proposed evaluation |
| :--- | :--- | :--- |
| Transformer mathematics and attention | How do vector projections, softmax and scaled dot products influence attention geometry? | Independent numerical derivations, shape checks, softmax stability, masking and controlled attention examples |
| LLM uncertainty and calibration | How well do probability-based uncertainty signals align with correctness? | Held-out tasks, probability calibration, Brier score, reliability plots and selective prediction risk |
| Flagship research study | Can a specific hypothesis improve a measured aspect of AI systems under matched constraints? | Literature review, open baseline, fixed hypothesis, meaningful datasets, repeated runs, actual resource measurements and transparent limitations |

A mathematical innovation should not be advertised as novel without investigating prior research and establishing a gap, useful experimental controls and credible evidence. This repository can support that process by demonstrating technical foundations and rigorous reproducibility. It does not confer an academic qualification or guarantee employment.
