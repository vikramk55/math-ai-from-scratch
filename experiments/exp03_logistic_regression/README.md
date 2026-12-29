# Mathematical AI from Scratch

## Experiment 03 — Logistic Regression: Probability, Likelihood, Convexity and Regularization

> **A reproducible mathematical machine learning study.** Extend the matrix model in [Experiment 02](../exp02_multivariable_linear_regression/README.md) to binary classification. Derive the Bernoulli likelihood, sigmoid, cross-entropy, gradient and Hessian from first principles; validate numerical behavior, compare learning rates, and investigate why a perfectly separable dataset has no finite unregularized optimum.

| Scope | Method | Evidence |
| :--- | :--- | :--- |
| Binary classification with two features and an intercept | Vectorized full-batch gradient descent, NumPy | 7 runs × 201 states |
| Probability and differential calculus | Bernoulli likelihood, logit-space BCE, chain rule | 24 gradient checks, 72 Hessian-entry checks |
| Convexity and optimization | Global curvature bound, damped Newton reference and independent exact/scalar solutions | 25 Python tests |
| Separation and regularization | Controlled overlapping and separable datasets | Threshold sweep, four measured figures, interactive browser lab |

[Quick start](#1-quick-start) · [Mathematical foundations](#3-mathematical-foundations) · [Gradient and Hessian derivations](#4-gradient-and-hessian) · [Optimization and regularization](#5-optimization-and-regularization) · [Results](#7-results-and-analysis) · [Verification](#8-verification-and-reproducibility) · [Interactive laboratory](#9-interactive-laboratory) · [Code walkthrough](research/CODE_WALKTHROUGH.md)

![Measured learning-rate comparison](results/learning_rate_comparison.png)

**Figure 1.** Measured training BCE for the four unregularized overlapping-data runs. The right panel isolates the first 20 updates; rates above the sufficient descent bound can increase the loss.

> This deterministic, controlled educational study verifies established logistic-regression mathematics. It is not a novel classification algorithm, evidence of generalization, or a production benchmark. The implementation and initial documentation were AI-assisted and are intended for independent reproduction and review.

---

## 1. Quick start

### 1.1 Requirements

| Requirement | Purpose |
| :--- | :--- |
| Python 3.12 (recommended) | Numerical implementation and automated tests |
| NumPy 2.3.5 | Vectorized arithmetic and linear algebra |
| Matplotlib 3.10.8 | Generate figures from measured evidence |
| Node.js 22 or later (optional) | Automated browser logic test |
| Modern web browser | Offline interactive laboratory |

Dependencies are pinned in the shared [requirements.txt](../../requirements.txt). No GPU, scikit-learn, automatic differentiation, ML framework, cloud service, API key or backend is needed.

### 1.2 Obtain the repository

Clone the repository using its HTTPS URL from the GitHub **Code** menu, or download and extract its ZIP. Open a terminal in the repository root containing `README.md`, `requirements.txt`, `experiments/` and `docs/`. Experiment 03 is a module in this repository, not a separate project environment.

### 1.3 Set up the isolated environment

Create the virtual environment once; reuse a healthy existing `.venv` from Experiments 01 and 02.

**Windows (PowerShell)**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import numpy, matplotlib; print(numpy.__version__, matplotlib.__version__)"
```

**macOS / Linux**

```bash
python3 --version
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -c "import numpy, matplotlib; print(numpy.__version__, matplotlib.__version__)"
```

If necessary, select an installed Python 3.12 on Windows with `py -3.12 -m venv .venv`. Using the local interpreter avoids changes to globally installed packages and does not require shell activation.

### 1.4 Run Experiment 03's automated tests

**Windows**

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp03_logistic_regression.tests.test_logistic_regression -v
```

**macOS / Linux**

```bash
./.venv/bin/python -m unittest experiments.exp03_logistic_regression.tests.test_logistic_regression -v
```

Expected:

```text
Ran 25 tests
OK
```

For combined verification of all three experiments:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
```

Expected with the original Experiment 01 and 02 test suites: 55 tests.

The optional, dependency-free JavaScript check is identical on Windows, macOS and Linux:

```bash
node experiments/exp03_logistic_regression/tests/browser_logic_test.js
```

Expected: `Browser logic, numerical parity, thresholds, controls, chart coordinates and textbook notation: PASS`.

### 1.5 Reproduce the numerical study

**Windows**

```powershell
.\.venv\Scripts\python.exe -m experiments.exp03_logistic_regression.logistic_regression --output-dir local_runs/exp03_logistic_regression/verification
Get-ChildItem .\local_runs\exp03_logistic_regression\verification
```

**macOS / Linux**

```bash
./.venv/bin/python -m experiments.exp03_logistic_regression.logistic_regression --output-dir local_runs/exp03_logistic_regression/verification
ls local_runs/exp03_logistic_regression/verification
```

Expected:

```text
Completed 7 runs, 1407 recorded states, 24 gradient checks and 72 Hessian checks.
Numerical derivatives, reference solutions and sufficient descent guarantee: PASS
Evidence: <absolute output directory>
```

The default is 200 updates. Use `--epochs` to request 1–2,000 updates. Keep reproductions in `local_runs/` (Git-ignored) to preserve the checked-in reference results. Omitting `--output-dir` writes to the experiment's committed `results/` directory.

### 1.6 Open the interactive laboratory

**Windows**

```powershell
Start-Process .\docs\exp03_logistic_regression\index.html
```

Alternatively, open [the HTML file](../../docs/exp03_logistic_regression/index.html) directly from the local filesystem or navigate through the deployed GitHub Pages research hub. The laboratory computes all seven runs independently in JavaScript. It does not require Python or a server.

---

## 2. Research question and experimental design

### 2.1 Motivation

Experiment 01 established the meaning of gradient descent on a scalar-feature quadratic. Experiment 02 generalized the design matrix, studied Hessian conditioning and verified a closed-form eigenmode recurrence. Logistic regression replaces the linear prediction with a probability, and replaces the quadratic loss with a negative log likelihood.

**Question:** How do probability-based loss, variable curvature and data separability affect optimization and the meaning of convergence?

Specific hypotheses:

1. The overlapping-label dataset admits a unique finite maximum-likelihood solution matching group probabilities.
2. The stable logit-space objective is numerically evaluable even for extremely large positive and negative logits.
3. The Hessian is positive semidefinite and changes with the parameter vector; a sufficient global descent bound can be computed from the design matrix.
4. A rate outside the sufficient interval can produce loss increases, but it need not diverge to infinity.
5. For strictly separable data, perfect classification does not imply that likelihood optimization has a finite solution.
6. An L2 penalty on the weights makes the separable example attain a finite solution.
7. Classification threshold changes the confusion matrix, but not probabilities or the fitted objective.

### 2.2 Controlled overlapping dataset

The dataset contains 24 observations at four feature combinations. Each group includes both positive and negative labels.

| Feature 1 | Feature 2 | Positive labels | Negative labels | Total | Observed positive fraction |
| ---: | ---: | ---: | ---: | ---: | :--- |
| −1 | −1 | 1 | 6 | 7 | $`\frac{1}{7}`$ |
| −1 | 1 | 3 | 2 | 5 | $`\frac{3}{5}`$ |
| 1 | −1 | 2 | 3 | 5 | $`\frac{2}{5}`$ |
| 1 | 1 | 6 | 1 | 7 | $`\frac{6}{7}`$ |

The dataset is balanced overall (12 positive and 12 negative labels), but not every group is balanced. Identical features have contradictory labels, so no deterministic classifier based only on the two features can perfectly classify all observations.

The four groups were constructed to match a logistic model with parameters

```math
\boldsymbol{\theta}_*=
\begin{bmatrix}
0\\
\ln 2\\
\ln 3
\end{bmatrix}.
```

This gives an independent, known reference for optimization. The labels are fixed counts, not random draws. See the expanded [dataset CSV](results/dataset_overlap.csv).

### 2.3 Controlled separable dataset

The second dataset contains one observation per feature combination:

| Feature 1 | Feature 2 | Label |
| ---: | ---: | ---: |
| −1 | −1 | 0 |
| −1 | 1 | 1 |
| 1 | −1 | 0 |
| 1 | 1 | 1 |

The label is completely determined by the sign of feature 2. This is intentionally separable and illustrates a different optimization regime. See [dataset CSV](results/dataset_separable.csv).

### 2.4 Notation and dimensions

| Symbol | Meaning | Dimensions |
| :--- | :--- | :--- |
| $`n`$ | Number of observations | 24 or 4 |
| $`A`$ | Design matrix with intercept column | $`n\times 3`$ |
| $`\boldsymbol{\theta}`$ | Intercept and weights | $`3\times 1`$ |
| $`\mathbf z`$ | Logit vector | $`n\times 1`$ |
| $`\mathbf p`$ | Predicted probabilities | $`n\times 1`$ |
| $`\mathbf y`$ | Binary labels | $`n\times 1`$ |
| $`L`$ | Mean binary cross-entropy (BCE) | scalar |
| $`J`$ | BCE plus optional ridge penalty | scalar |
| $`\lambda`$ | Nonnegative ridge strength | scalar |
| $`H`$ | Hessian of the objective | $`3\times 3`$ |

---

## 3. Mathematical foundations

### 3.1 From linear regression to logistic regression

In Experiment 02 the regression prediction was the affine function itself:

```math
\widehat y_i=b+w_1x_{i1}+w_2x_{i2}.
```

This can output any real value. A probability must lie between zero and one. Instead of interpreting the affine predictor as a probability directly, call it the **logit**:

```math
z_i=b+w_1x_{i1}+w_2x_{i2}.
```

Define the sigmoid function:

```math
\boxed{
\sigma(z)=\frac{1}{1+e^{-z}}
}
```

For example:

```math
\sigma(0)=\frac{1}{2},\qquad
\sigma(\ln 3)=\frac{3}{4},\qquad
\sigma(-\ln 3)=\frac{1}{4}.
```

For every finite real logit,

```math
0<\sigma(z)<1,\qquad
\lim_{z\to-\infty}\sigma(z)=0,\qquad
\lim_{z\to\infty}\sigma(z)=1.
```

The binary model predicts

```math
p_i=P(y_i=1\mid\mathbf x_i)=\sigma(z_i),
\qquad P(y_i=0\mid\mathbf x_i)=1-p_i.
```

It is a linear model in log-odds space, not in probability space.

### 3.2 Odds and the logit function

For an event with probability $`p`$, the odds are $`p/(1-p)`$. Starting from the sigmoid:

```math
\begin{aligned}
p&=\frac{1}{1+e^{-z}},\\
1-p&=\frac{e^{-z}}{1+e^{-z}},\\
\frac{p}{1-p}&=e^z.
\end{aligned}
```

Take the natural logarithm:

```math
\boxed{
\ln\left(\frac{p}{1-p}\right)=z=b+w_1x_1+w_2x_2
}
```

A one-unit increase in feature $`x_j`$ while holding other features fixed multiplies the odds by $`e^{w_j}`$. It does not add a constant amount to the probability.

For the overlapping experiment, $`w_1=\ln 2`$ and $`w_2=\ln 3`$ imply odds multipliers 2 and 3 per unit change.

### 3.3 Matrix notation

As in Experiment 02, prepend a column of ones and put the intercept first:

```math
A=
\begin{bmatrix}
1 & x_{11} & x_{12}\\
1 & x_{21} & x_{22}\\
\vdots & \vdots & \vdots\\
1 & x_{n1} & x_{n2}
\end{bmatrix},
\qquad
\boldsymbol{\theta}=
\begin{bmatrix}
b\\w_1\\w_2
\end{bmatrix}.
```

The logit vector and probability vector are

```math
\mathbf z=A\boldsymbol{\theta},
\qquad
\mathbf p=\sigma(\mathbf z)=
\begin{bmatrix}
\sigma(z_1)\\
\sigma(z_2)\\
\vdots\\
\sigma(z_n)
\end{bmatrix}.
```

The sigmoid operates element by element, not as a matrix inverse.

### 3.4 Bernoulli distribution

For a single binary observation, $`y_i\in\{0,1\}`$, the conditional probability of its observed label can be written compactly:

```math
P(y_i\mid\mathbf x_i;\boldsymbol{\theta})
=p_i^{y_i}(1-p_i)^{1-y_i}.
```

Verify both cases:

```math
\begin{aligned}
y_i=1&:\quad p_i^1(1-p_i)^0=p_i,\\
y_i=0&:\quad p_i^0(1-p_i)^1=1-p_i.
\end{aligned}
```

Under the model's conditional-independence assumption, the likelihood of the observed labels is

```math
\mathcal L(\boldsymbol{\theta})
=\prod_{i=1}^{n}p_i^{y_i}(1-p_i)^{1-y_i}.
```

Multiplication of many small probabilities can underflow. The logarithm transforms a product into a sum and is strictly increasing, so maximizing the log likelihood gives the same maximizing parameters when the maximum is attained.

```math
\ln\mathcal L(\boldsymbol{\theta})
=\sum_{i=1}^{n}
\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right].
```

### 3.5 Binary cross-entropy (negative log likelihood)

To formulate a minimization problem, negate the average log likelihood:

```math
\boxed{
L(\boldsymbol{\theta})=-\frac{1}{n}
\sum_{i=1}^{n}
\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]
}
```

For a single observation:

```math
\ell_i=
\begin{cases}
-\ln p_i,& y_i=1,\\
-\ln(1-p_i),& y_i=0.
\end{cases}
```

For a positive label, predicting a probability of 0.9 incurs a smaller loss than predicting 0.1. Both probability quality and confidence matter.

At initialization all parameters are zero, so all probabilities are one-half. For either label:

```math
\ell_i=-\ln\left(\frac{1}{2}\right)=\ln 2,
\qquad
L(\mathbf 0)=\ln 2\approx 0.693147.
```

### 3.6 Derive a stable logit-space loss

The probability-space expression is mathematically correct for finite logits, but floating-point arithmetic can round a probability to exactly zero or one. Directly taking its logarithm may then yield infinities or undefined expressions.

Since

```math
\ln p_i=z_i-\ln(1+e^{z_i}),
\qquad
\ln(1-p_i)=-\ln(1+e^{z_i}),
```

substitute into the BCE for observation $`i`$:

```math
\begin{aligned}
\ell_i
&=-y_i\left[z_i-\ln(1+e^{z_i})\right]
 +(1-y_i)\ln(1+e^{z_i})\\
&=\ln(1+e^{z_i})-y_iz_i.
\end{aligned}
```

An equivalent expression for binary labels is

```math
\boxed{
\ell_i=\ln\left(1+\exp\left((1-2y_i)z_i\right)\right)
}
```

When $`y_i=0`$, the argument is $`z_i`$; when $`y_i=1`$, it is $`-z_i`$. The latter expression avoids subtracting two nearly equal large terms for a confident correct positive prediction.

Let $`s=(1-2y_i)z_i`$. Factor the largest exponential:

```math
\boxed{
\ln(1+e^s)=\max(0,s)+\ln(1+e^{-|s|})
}
```

The exponential on the right has a nonpositive argument, so it cannot overflow for finite input. Python computes this with `numpy.logaddexp(0, s)`; JavaScript uses `Math.log1p` on the nonpositive exponential. The actual model does not clip probabilities for loss evaluation.

Similarly, sigmoid is evaluated using

```math
\sigma(z)=
\begin{cases}
\dfrac{1}{1+e^{-z}}, & z\geq 0,\\[6pt]
\dfrac{e^z}{1+e^z}, & z<0.
\end{cases}
```

The extreme-logit test uses logits of magnitude 1,000 and verifies finite, correct loss without overflow. Floating-point probabilities can still round to exactly zero or one; the logit-space loss remains stable.

---

## 4. Gradient and Hessian

### 4.1 Derivative of the sigmoid

Beginning with

```math
\sigma(z)=(1+e^{-z})^{-1},
```

apply the chain rule:

```math
\begin{aligned}
\frac{d\sigma}{dz}
&=-(1+e^{-z})^{-2}\frac{d}{dz}(1+e^{-z})\\
&=-(1+e^{-z})^{-2}(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}.
\end{aligned}
```

And

```math
1-\sigma(z)=\frac{e^{-z}}{1+e^{-z}}.
```

Multiplying the expressions gives

```math
\boxed{
\frac{d\sigma}{dz}=\sigma(z)(1-\sigma(z))
}.
```

### 4.2 Differentiate BCE with respect to the probability

Holding the label constant,

```math
\begin{aligned}
\ell_i&=-y_i\ln p_i-(1-y_i)\ln(1-p_i),\\
\frac{\partial\ell_i}{\partial p_i}
&=-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}.
\end{aligned}
```

The label and its complement are constant coefficients, just as the fixed feature values were in Experiments 01 and 02.

### 4.3 Differentiate with respect to the logit

Using the chain rule and the derivative of the sigmoid,

```math
\begin{aligned}
\frac{\partial\ell_i}{\partial z_i}
&=\frac{\partial\ell_i}{\partial p_i}
\frac{\partial p_i}{\partial z_i}\\
&=\left(-\frac{y_i}{p_i}
+\frac{1-y_i}{1-p_i}\right)p_i(1-p_i)\\
&=-y_i(1-p_i)+(1-y_i)p_i\\
&=-y_i+y_ip_i+p_i-y_ip_i\\
&=p_i-y_i.
\end{aligned}
```

Thus,

```math
\boxed{\frac{\partial\ell_i}{\partial z_i}=p_i-y_i}.
```

The factors from the log derivative and sigmoid derivative cancel. This clean result is why the probability-space BCE and sigmoid combine naturally for binary classification.

### 4.4 Independent derivation directly from logits

Differentiate the alternative loss expression:

```math
\begin{aligned}
\ell_i&=\ln(1+e^{z_i})-y_iz_i,\\
\frac{\partial\ell_i}{\partial z_i}
&=\frac{e^{z_i}}{1+e^{z_i}}-y_i
=\sigma(z_i)-y_i.
\end{aligned}
```

Both derivations yield the same gradient. The code evaluates the residual as $`-\,\sigma(-z_i)`$ for positive labels and $`\sigma(z_i)`$ for negative labels to avoid cancellation for highly confident positive predictions.

### 4.5 Partial differentiation with respect to each parameter

For two features,

```math
z_i=b+w_1x_{i1}+w_2x_{i2},
```

so

```math
\frac{\partial z_i}{\partial b}=1,\qquad
\frac{\partial z_i}{\partial w_1}=x_{i1},\qquad
\frac{\partial z_i}{\partial w_2}=x_{i2}.
```

Apply the chain rule to the mean loss:

```math
\begin{aligned}
\frac{\partial L}{\partial b}
&=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i),\\
\frac{\partial L}{\partial w_1}
&=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)x_{i1},\\
\frac{\partial L}{\partial w_2}
&=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)x_{i2}.
\end{aligned}
```

For instance, while differentiating $`w_1x_{i1}`$ with respect to $`w_1`$, the feature $`x_{i1}`$ is constant, but it multiplies the derivative of $`w_1`$. Therefore the term contributes $`x_{i1}`$, not zero.

### 4.6 Assemble the vector gradient

The three summations above are precisely the row-by-column products of $`A^T`$ and the residual vector:

```math
\nabla_{\boldsymbol{\theta}}L
=\frac{1}{n}
\begin{bmatrix}
\sum_{i=1}^n(p_i-y_i)\\
\sum_{i=1}^n(p_i-y_i)x_{i1}\\
\sum_{i=1}^n(p_i-y_i)x_{i2}
\end{bmatrix}.
```

Therefore,

```math
\boxed{
\nabla_{\boldsymbol{\theta}}L
=\frac{1}{n}A^T(\mathbf p-\mathbf y)
}.
```

Dimension check:

```math
(3\times n)(n\times 1)=3\times 1.
```

Unlike the MSE gradient in Experiment 02, BCE has no leading factor of two.

### 4.7 Differentiate the gradient: the Hessian

Let $`A_{ij}`$ denote the entry in observation row $`i`$ and design column $`j`$. The gradient's component $`j`$ is

```math
g_j=\frac{1}{n}\sum_{i=1}^n A_{ij}(p_i-y_i).
```

Differentiate with respect to parameter $`\theta_k`$:

```math
\begin{aligned}
H_{jk}
&=\frac{\partial g_j}{\partial\theta_k}\\
&=\frac{1}{n}\sum_{i=1}^n
A_{ij}\frac{\partial p_i}{\partial z_i}
\frac{\partial z_i}{\partial\theta_k}\\
&=\frac{1}{n}\sum_{i=1}^n A_{ij}p_i(1-p_i)A_{ik}.
\end{aligned}
```

Define the diagonal matrix of curvature weights:

```math
R=
\begin{bmatrix}
p_1(1-p_1)&0&\cdots&0\\
0&p_2(1-p_2)&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&p_n(1-p_n)
\end{bmatrix}.
```

Then,

```math
\boxed{H_L=\frac{1}{n}A^TRA}.
```

Because $`R`$ depends on the predicted probabilities, the Hessian changes during training. There is no constant-Hessian closed-form gradient descent recurrence like the one obtained in Experiment 02.

### 4.8 Convexity

For any vector $`\mathbf v\in\mathbb R^3`$,

```math
\begin{aligned}
\mathbf v^TH_L\mathbf v
&=\frac{1}{n}\mathbf v^TA^TRA\mathbf v\\
&=\frac{1}{n}\sum_{i=1}^n
p_i(1-p_i)(A\mathbf v)_i^2\\
&\geq 0.
\end{aligned}
```

The Hessian is positive semidefinite, so the objective is convex. In exact arithmetic, all entries $`p_i(1-p_i)`$ are strictly positive at finite parameters. Thus with full column rank, the Hessian is positive definite at every finite parameter vector and the objective is strictly convex.

**Important distinction:** strict convexity guarantees at most one finite minimizer if one exists. It does not guarantee that a finite minimizer is attained. The separable dataset demonstrates this distinction.

---

## 5. Optimization and regularization

### 5.1 L2 penalty on the weights

Introduce a nonnegative ridge strength $`\lambda`$ and retain an unpenalized intercept:

```math
J(\boldsymbol{\theta})
=L(\boldsymbol{\theta})+
\frac{\lambda}{2}(w_1^2+w_2^2).
```

Define

```math
P=
\begin{bmatrix}
0&0&0\\
0&1&0\\
0&0&1
\end{bmatrix}.
```

The penalty equals $`\frac{\lambda}{2}\boldsymbol{\theta}^TP\boldsymbol{\theta}`$. Differentiating:

```math
\begin{aligned}
\frac{\partial}{\partial b}\frac{\lambda}{2}(w_1^2+w_2^2)&=0,\\
\frac{\partial}{\partial w_1}\frac{\lambda}{2}(w_1^2+w_2^2)&=\lambda w_1,\\
\frac{\partial}{\partial w_2}\frac{\lambda}{2}(w_1^2+w_2^2)&=\lambda w_2.
\end{aligned}
```

The objective gradient and Hessian become

```math
\boxed{
\nabla J=\frac{1}{n}A^T(\mathbf p-\mathbf y)+\lambda P\boldsymbol{\theta}
}
```

```math
\boxed{
H_J=\frac{1}{n}A^TRA+\lambda P
}.
```

The experiment reports both the unpenalized BCE and the penalized objective. Comparisons across penalties must distinguish these quantities.

### 5.2 Gradient descent update

Choose a learning rate $`\eta>0`$:

```math
\boxed{
\boldsymbol{\theta}_{t+1}
=\boldsymbol{\theta}_t-\eta\nabla J(\boldsymbol{\theta}_t)
}.
```

The parameters are updated simultaneously from the same old vector. Written component-wise:

```math
\begin{aligned}
b_{t+1}&=b_t-\frac{\eta}{n}\sum_i(p_i-y_i),\\
w_{j,t+1}&=w_{j,t}-
\eta\left[\frac{1}{n}\sum_i(p_i-y_i)x_{ij}+\lambda w_{j,t}\right].
\end{aligned}
```

Here the probabilities are evaluated at iteration $`t`$.

### 5.3 Worked numerical example: initialization and the first update

Use the overlapping dataset with zero initialization and no penalty.

For each group, the sum of probability residuals equals $`N_gp-k_g`$, where $`N_g`$ is the group size and $`k_g`$ the positive count. Initially $`p=1/2`$.

| Group | $`N_g`$ | $`k_g`$ | Sum of residuals $`N_g/2-k_g`$ |
| :--- | ---: | ---: | ---: |
| (−1, −1) | 7 | 1 | 2.5 |
| (−1, 1) | 5 | 3 | −0.5 |
| (1, −1) | 5 | 2 | 0.5 |
| (1, 1) | 7 | 6 | −2.5 |

The intercept derivative is

```math
\frac{\partial L}{\partial b}
=\frac{2.5-0.5+0.5-2.5}{24}=0.
```

For the first weight:

```math
\begin{aligned}
\frac{\partial L}{\partial w_1}
&=\frac{(-1)(2.5)+(-1)(-0.5)+(1)(0.5)+(1)(-2.5)}{24}\\
&=\frac{-4}{24}=-\frac{1}{6}.
\end{aligned}
```

For the second weight:

```math
\begin{aligned}
\frac{\partial L}{\partial w_2}
&=\frac{(-1)(2.5)+(1)(-0.5)+(-1)(0.5)+(1)(-2.5)}{24}\\
&=\frac{-6}{24}=-\frac{1}{4}.
\end{aligned}
```

Thus the initial gradient is

```math
\nabla L(\mathbf 0)=
\begin{bmatrix}
0\\-\frac{1}{6}\\-\frac{1}{4}
\end{bmatrix}.
```

For learning rate one,

```math
\boldsymbol{\theta}_1=
\begin{bmatrix}0\\0\\0\end{bmatrix}-
1\begin{bmatrix}0\\-\frac{1}{6}\\-\frac{1}{4}\end{bmatrix}
=
\begin{bmatrix}0\\\frac{1}{6}\\\frac{1}{4}\end{bmatrix}.
```

The first observation's logit is

```math
z_1=-\frac{1}{6}-\frac{1}{4}=-\frac{5}{12}.
```

Substitute the four group logits into the stable BCE expression. The measured first-step objective is approximately 0.615800, compared with 0.693147 at initialization. The first-gradient and first-update tests independently check the exact fractions above.

### 5.4 Global curvature bound

The sigmoid curvature weight is bounded:

```math
p(1-p)=\frac{1}{4}-\left(p-\frac{1}{2}\right)^2
\leq\frac{1}{4}.
```

Thus, for all parameter vectors, the Hessian is bounded in the positive-semidefinite ordering:

```math
H_J(\boldsymbol{\theta})
\preceq
\frac{1}{4n}A^TA+\lambda P.
```

Let

```math
M=\frac{1}{4n}A^TA+\lambda P,
\qquad
B=\lambda_{\max}(M).
```

The constant $`B`$ is a global Lipschitz bound on the gradient. In these examples it is attained at zero logits because all probabilities are one-half. It is not a constant Hessian during training.

For the overlapping data, calculate the design Gram matrix:

```math
A^TA=
\begin{bmatrix}
24&0&0\\
0&24&4\\
0&4&24
\end{bmatrix}.
```

Without ridge,

```math
M=\frac{1}{96}
\begin{bmatrix}
24&0&0\\
0&24&4\\
0&4&24
\end{bmatrix}
=
\begin{bmatrix}
\frac{1}{4}&0&0\\
0&\frac{1}{4}&\frac{1}{24}\\
0&\frac{1}{24}&\frac{1}{4}
\end{bmatrix}.
```

The intercept direction has eigenvalue one-quarter. The two feature directions proportional to $`(1,1)^T`$ and $`(1,-1)^T`$ have eigenvalues $`1/4+1/24`$ and $`1/4-1/24`$ respectively.

```math
\lambda_{\min}(M)=\frac{5}{24},
\qquad B=\frac{7}{24}.
```

### 5.5 Sufficient learning-rate interval

The smoothness inequality for a differentiable function with gradient Lipschitz constant $`B`$ is

```math
J(\boldsymbol{\theta}+\mathbf d)
\leq J(\boldsymbol{\theta})
+\nabla J(\boldsymbol{\theta})^T\mathbf d
+\frac{B}{2}\|\mathbf d\|_2^2.
```

Let $`\mathbf d=-\eta\mathbf g`$ with $`\mathbf g=\nabla J(\boldsymbol{\theta})`$:

```math
\begin{aligned}
J(\boldsymbol{\theta}-\eta\mathbf g)
&\leq J(\boldsymbol{\theta})
-\eta\|\mathbf g\|_2^2
+\frac{B\eta^2}{2}\|\mathbf g\|_2^2\\
&=J(\boldsymbol{\theta})-
\eta\left(1-\frac{B\eta}{2}\right)\|\mathbf g\|_2^2.
\end{aligned}
```

A sufficient condition for a strict decrease whenever the gradient is nonzero is

```math
\boxed{0<\eta<\frac{2}{B}}.
```

For unregularized overlapping data,

```math
\eta_{\mathrm{limit}}
=\frac{2}{7/24}
=\frac{48}{7}\approx6.857143.
```

This is a **sufficient global guarantee**, not an exact universal instability boundary. Unlike Experiment 02, curvature varies with the iterates. Above the bound, loss may still decrease in some steps, increase in others, or exhibit oscillatory behavior.

### 5.6 Why normal equations no longer solve the optimization problem

Set the unregularized gradient to zero:

```math
A^T\left(\sigma(A\boldsymbol{\theta}_*)-\mathbf y\right)=\mathbf 0.
```

The sigmoid introduces nonlinearity in the parameter vector; there is no general normal-equation matrix inverse that solves this system. A separate iterative Newton reference uses the local quadratic approximation.

```math
H_J(\boldsymbol{\theta}_t)\mathbf d_t=\nabla J(\boldsymbol{\theta}_t),
\qquad
\boldsymbol{\theta}_{t+1}
=\boldsymbol{\theta}_t-\alpha_t\mathbf d_t.
```

In code, `numpy.linalg.solve` solves the linear system instead of forming an explicit inverse. Backtracking chooses a step length that sufficiently reduces the objective. Stop when the infinity norm of the gradient is at most $`10^{-12}`$.

The Newton reference is checked against the exact overlapping optimum and an independent scalar bisection for the separable ridge case. The overlapping ridge reference is numerically certified by stationarity of a strictly convex objective.

### 5.7 Exact overlapping optimum from group proportions

At the constructed vector $`\boldsymbol{\theta}_*=(0,\ln2,\ln3)^T`$, the four logits are

```math
\begin{aligned}
z(-1,-1)&=-\ln 2-\ln 3=-\ln 6,\\
z(-1,1)&=-\ln 2+\ln 3=\ln(3/2),\\
z(1,-1)&=\ln 2-\ln 3=\ln(2/3),\\
z(1,1)&=\ln 2+\ln 3=\ln 6.
\end{aligned}
```

The probabilities therefore are

```math
\begin{bmatrix}
1/7\\3/5\\2/5\\6/7
\end{bmatrix},
```

exactly matching the observed group proportions. The summed residual within each group is zero:

```math
\sum_{i\in g}(p_i-y_i)=N_gp_g-k_g=0.
```

Because observations in a group share identical design rows, their gradient contributions cancel:

```math
\nabla L(\boldsymbol{\theta}_*)=
\frac{1}{n}\sum_g\mathbf a_g(N_gp_g-k_g)
=\mathbf 0.
```

The design is full rank and the loss is strictly convex for finite parameters, so this stationary point is the unique global minimizer. This also provides a check independent of both gradient descent and Newton iteration.

### 5.8 Complete separation: perfect classification without a finite optimum

For the separable data, let the parameters be

```math
\boldsymbol{\theta}(c)=
\begin{bmatrix}0\\0\\c\end{bmatrix},
\qquad c>0.
```

For each positive observation the logit is $`c`$; for each negative observation it is $`-c`$. With threshold one-half all four labels are predicted correctly for every positive $`c`$.

The mean BCE is

```math
\boxed{
L(\boldsymbol{\theta}(c))=\ln(1+e^{-c})
}.
```

As $`c`$ increases, this loss decreases:

```math
\frac{dL}{dc}=-\frac{1}{1+e^c}<0.
```

And

```math
\lim_{c\to\infty}L(\boldsymbol{\theta}(c))=0.
```

For every finite vector the exact BCE remains positive, so the infimum is zero but no finite parameter vector attains it. The code deliberately does not report a fictional finite least-squares-style reference for this unregularized case.

### 5.9 Why ridge regularization restores a finite optimum

On the separable data, reflection symmetry implies zero intercept and zero first weight at the unique ridge optimum. For the remaining weight $`c`$,

```math
J(c)=\ln(1+e^{-c})+\frac{\lambda}{2}c^2.
```

Differentiate:

```math
\frac{dJ}{dc}=-\frac{1}{1+e^c}+\lambda c.
```

Setting the derivative equal to zero,

```math
\boxed{
\lambda c=\frac{1}{1+e^c}
}.
```

The left side increases with positive $`c`$ and the right side decreases. At zero the left side is zero and the right side is one-half; for sufficiently large $`c`$ the left side exceeds the right. There is exactly one positive root.

The derivative is strictly increasing:

```math
\frac{d^2J}{dc^2}=\frac{e^c}{(1+e^c)^2}+\lambda>0.
```

For $`\lambda=0.1`$, independent bisection and damped Newton agree on

```math
c_*\approx1.6335061702.
```

The full objective is strictly convex. The weight penalty prevents unbounded weight growth; because the data contain both classes, the unpenalized intercept cannot escape to infinity at bounded objective with bounded weights. This ensures attainment in the controlled ridge problem.

---

## 6. Protocol and independent verification

### 6.1 Experimental runs

All runs use zero initialization, full-batch gradient descent, and 200 updates. State zero is included.

| Run | Dataset | Learning rate | Ridge |
| :--- | :--- | ---: | ---: |
| Overlap slow | Overlap | 0.1 | 0 |
| Overlap baseline | Overlap | 1 | 0 |
| Overlap safe | Overlap | 6 | 0 |
| Overlap aggressive | Overlap | 20 | 0 |
| Overlap ridge | Overlap | 1 | 0.1 |
| Separable unregularized | Separable | 1 | 0 |
| Separable ridge | Separable | 1 | 0.1 |

Total recorded states:

```math
7\times(200+1)=1\,407.
```

All training metrics use the same observations used for fitting. No holdout or test-set generalization measurement is claimed. Comparing regularized and unregularized objectives requires care: they are different objectives.

### 6.2 Finite-difference verification of the gradient

Perturb one parameter at a time by $`\varepsilon=10^{-5}`$ around either zero or a fixed nonzero probe vector.

```math
g_j^{\mathrm{FD}}=
\frac{J(\boldsymbol{\theta}+\varepsilon\mathbf e_j)
-J(\boldsymbol{\theta}-\varepsilon\mathbf e_j)}
{2\varepsilon}.
```

Check four geometry/penalty configurations, two probe points and three components:

```math
4\times2\times3=24.
```

Require absolute error below $`10^{-7}`$.

### 6.3 Finite differences of the gradient verify the Hessian

Compute each column of the numerical Hessian by perturbing the corresponding parameter:

```math
H_{jk}^{\mathrm{FD}}=
\frac{g_j(\boldsymbol{\theta}+\varepsilon\mathbf e_k)
-g_j(\boldsymbol{\theta}-\varepsilon\mathbf e_k)}
{2\varepsilon}.
```

The four configurations and two probe points yield

```math
4\times2\times3\times3=72
```

entry-wise comparisons. Require absolute error below $`10^{-7}`$.

The analytical gradient is separately checked against independent loss evaluations. Together, these tests validate both differential calculations.

### 6.4 Verify stationarity and analytical reference

For the finite-reference cases, record the infinity norm of the reference gradient and the final objective gap:

```math
\|\nabla J(\boldsymbol{\theta}_*)\|_\infty,
\qquad
\Delta J_t=J(\boldsymbol{\theta}_t)-J(\boldsymbol{\theta}_*).
```

Require the Newton reference gradient norm below $`10^{-10}`$ and agreement within $`10^{-10}`$ for the two independently known solutions. Tiny negative objective gaps may arise from rounding; raw evidence is retained, and the chart floors them for logarithmic visualization.

For rates inside the sufficient interval, the program asserts no objective increase greater than $`10^{-12}`$ between successive states.

### 6.5 Classification and probability metrics

A threshold $`\tau`$ defines predicted labels:

```math
\widehat y_i=
\begin{cases}
1,&p_i\geq\tau,\\
0,&p_i<\tau.
\end{cases}
```

For a threshold strictly between zero and one, the decision boundary in feature space is

```math
\boxed{
b+w_1x_1+w_2x_2=
\ln\left(\frac{\tau}{1-\tau}\right)
}.
```

At threshold one-half, the right-hand side becomes zero. If all weights are zero, there is no unique separating line.

Define the confusion matrix by true labels along rows and predicted labels along columns:

```math
C=
\begin{bmatrix}
\mathrm{TN}&\mathrm{FP}\\
\mathrm{FN}&\mathrm{TP}
\end{bmatrix}.
```

Accuracy, precision and recall are

```math
\begin{aligned}
\mathrm{Accuracy}&=\frac{\mathrm{TP}+\mathrm{TN}}
{\mathrm{TP}+\mathrm{TN}+\mathrm{FP}+\mathrm{FN}},\\
\mathrm{Precision}&=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\\
\mathrm{Recall}&=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}.
\end{aligned}
```

The F1 score is the harmonic mean of precision and recall:

```math
F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}
{\mathrm{Precision}+\mathrm{Recall}}.
```

Denominators of zero produce a reported zero by explicit convention. The Brier score measures probability error and is independent of the classification threshold:

```math
\mathrm{Brier}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2.
```

BCE and Brier evaluate probabilistic predictions differently. Accuracy, precision, recall and F1 depend on the chosen threshold.

---

## 7. Results and analysis

### 7.1 Curvature and sufficient learning rates

Actual computed results, rounded for readability:

| Geometry | Ridge | Minimum eigenvalue at zero | Maximum eigenvalue at zero / global bound | Sufficient rate limit |
| :--- | ---: | ---: | ---: | ---: |
| Overlap | 0 | 0.208333 | 0.291667 | 6.857143 |
| Overlap | 0.1 | 0.250000 | 0.391667 | 5.106383 |
| Separable | 0 | 0.250000 | 0.250000 | 8.000000 |
| Separable | 0.1 | 0.250000 | 0.350000 | 5.714286 |

The values at zero come from the exact matrix evaluated by NumPy. The program also computes the global spectral upper bound. These specific symmetric designs make their maximum eigenvalues coincide at zero.

### 7.2 Measured reference solutions

| Geometry / penalty | Intercept | Weight 1 | Weight 2 | Reference objective |
| :--- | ---: | ---: | ---: | ---: |
| Overlap, no ridge | 0 | 0.693147 | 1.098612 | 0.519656 |
| Overlap, ridge 0.1 | 0 | 0.437557 | 0.708944 | 0.572528 |
| Separable, no ridge | — | — | — | No finite optimum |
| Separable, ridge 0.1 | 0 | 0 | 1.633506 | 0.311767 |

The actual intercepts may be tiny nonzero floating-point values. The table rounds them to zero. See [reference solutions](results/reference_solutions.csv).

### 7.3 Measured outcomes after 200 gradient updates

| Run | BCE | Penalized objective | Weight norm | Training accuracy | Objective increases |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Overlap slow | 0.519795 | 0.519795 | 1.255540 | 75% | 0 |
| Overlap baseline | 0.519656 | 0.519656 | 1.299000 | 75% | 0 |
| Overlap safe | 0.519656 | 0.519656 | 1.299000 | 75% | 0 |
| Overlap aggressive | 0.556750 | 0.556750 | 1.088818 | 66.67% | 150 |
| Overlap ridge | 0.537825 | 0.572528 | 0.833102 | 75% | 0 |
| Separable unregularized | 0.005036 | 0.005036 | 5.288615 | 100% | 0 |
| Separable ridge | 0.178350 | 0.311767 | 1.633506 | 100% | 0 |

All 28 observations are synthetic; these are training metrics, not held-out performance. An objective increase is counted when the change exceeds $`10^{-12}`$.

The aggressive run is sensitive to floating-point perturbations because repeated overshooting can amplify small numerical differences. Its last iterate and increase count may vary across environments (including JavaScript). The meaningful invariant is observed loss increases and poor convergence across a tail of iterates; no claim of an identical aggressive trajectory is made.

### 7.4 Optimization speed on the overlapping dataset

At learning rate 1, the objective first reaches within $`10^{-6}`$ of the finite optimum at update 34. At rate 6, it does so at update 5. Rate 0.1 does not reach this target within 200 updates. This is an iteration-count comparison for this controlled setup, not a wall-clock acceleration claim.

![Measured reference gap and gradient norm](results/optimality_verification.png)

**Figure 2.** The objective gap and gradient norm for the four unregularized overlap runs, drawn from the measured states. The plotting floor $`10^{-16}`$ only prevents invalid logarithms; CSV values are unchanged.

At rate 20 the objective already rises from 0.693147 to 1.044449 on the first update. The measured run repeatedly overshoots. A rate above the sufficient bound is not automatically divergent to infinity.

### 7.5 Separation and regularization findings

![Measured separable learning curves and weight norms](results/separation_regularization.png)

**Figure 3.** Both runs fit the same separable observations with the same rate. The unregularized weight norm grows while BCE decreases; the regularized run settles near its finite optimum. The left panel reports unpenalized BCE for both runs.

| Updates | Unregularized BCE | Unregularized weight norm | Ridge objective | Ridge weight norm |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.693147 | 0 | 0.693147 | 0 |
| 10 | 0.098951 | 2.263243 | 0.312494 | 1.555545 |
| 50 | 0.020295 | 3.887211 | 0.311767 | 1.633505 |
| 100 | 0.010109 | 4.589246 | 0.311767 | 1.633506 |
| 200 | 0.005036 | 5.288615 | 0.311767 | 1.633506 |

Both reach perfect training classification at threshold one-half. The regularized solution has smaller weights and less extreme probabilities. It is not meaningful to call one method better solely from training accuracy.

### 7.6 Probability and decision boundaries

![Measured decision boundaries and probabilities](results/decision_boundaries.png)

**Figure 4.** Probability fields from the final measured parameters of overlap safe and separable ridge. Labels show the number of positive observations out of the total in each group. The dark line is the threshold-one-half decision boundary.

For the overlap safe run, the model matches the group probabilities to numerical precision. At threshold one-half:

```math
C=
\begin{bmatrix}
9&3\\
3&9
\end{bmatrix}.
```

Therefore,

```math
\begin{aligned}
\mathrm{Accuracy}&=\frac{9+9}{24}=\frac{3}{4},\\
\mathrm{Precision}&=\frac{9}{9+3}=\frac{3}{4},\\
\mathrm{Recall}&=\frac{9}{9+3}=\frac{3}{4},\\
F_1&=\frac{3}{4}.
\end{aligned}
```

The maximum achievable deterministic accuracy using only these feature groups is the sum of the majority counts divided by 24:

```math
\frac{6+3+3+6}{24}=\frac{18}{24}=75\%.
```

A perfect score is not possible from these features because labels conflict within groups. The finite optimum still produces good probability estimates for the deliberately constructed counts.

### 7.7 Threshold sensitivity

The fixed, fitted overlap-safe model is evaluated at three thresholds. No retraining occurs.

| Threshold | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 11 | 6 | 6 | 1 | 0.708333 | 0.647059 | 0.916667 | 0.758621 |
| 0.5 | 9 | 9 | 3 | 3 | 0.750000 | 0.750000 | 0.750000 | 0.750000 |
| 0.8 | 6 | 11 | 1 | 6 | 0.708333 | 0.857143 | 0.500000 | 0.631579 |

All three have the same BCE (approximately 0.519656) and Brier score (approximately 0.171429). As expected, a higher threshold reduces positive classifications, trading recall for precision in this dataset.

The threshold maximizing F1 here is not necessarily the threshold maximizing accuracy. Threshold selection in real applications should use independent validation data and application-specific costs.

### 7.8 What the experiment demonstrates — and what it does not

- The logistic loss has a simple vector gradient despite its nonlinear probabilities.
- The Hessian is parameter-dependent and admits a global upper bound.
- The sufficient safe interval predicts monotonic descent but cannot classify every rate outside it.
- Perfect training accuracy is not a proof of a finite maximum-likelihood solution.
- Regularization changes the objective and can restore a finite parameter solution.
- Classification thresholds affect label metrics, not the probabilities or fitted likelihood.
- The tiny, deterministic constructed datasets cannot establish generalization, calibration on unseen observations, runtime superiority or scientific novelty.

---

## 8. Verification and reproducibility

### 8.1 Reference verification summary

| Check | Measured result | Acceptance |
| :--- | :--- | :--- |
| Experiment 03 Python tests | 25 passed | All pass |
| Independent browser logic | Passed | Stable-run parity, aggressive qualitative behavior, threshold and control checks |
| Gradient component checks | 24; max $`1.21070\times10^{-11}`$ | Below $`10^{-7}`$ |
| Hessian entry checks | 72; max $`9.96414\times10^{-12}`$ | Below $`10^{-7}`$ |
| Exact overlap vs Newton | Max parameter difference $`2.22045\times10^{-15}`$ | Within $`10^{-10}`$ |
| Separable ridge bisection vs Newton | Max parameter difference $`2.22045\times10^{-16}`$ | Within $`10^{-10}`$ |
| Finite reference stationarity | Maximum infinity norm $`1.54737\times10^{-15}`$ | Below $`10^{-10}`$ |
| Sufficient descent | No counted increases for rates in interval | Required |

See the [verification report](research/VERIFICATION.md) and [actual test output](results/test_report.txt). Small floating-point differences across systems are expected.

### 8.2 Evidence inventory

| File | What to inspect |
| :--- | :--- |
| [summary.csv](results/summary.csv) | Seven final run summaries, weights, losses, metrics, rate limits |
| [trajectories.csv](results/trajectories.csv) | All 1,407 states, objective, BCE, norm, gradient norm, reference gap |
| [gradient_checks.csv](results/gradient_checks.csv) | 24 analytical/numerical derivative components |
| [hessian_checks.csv](results/hessian_checks.csv) | 72 analytical/numerical Hessian entries |
| [curvature.csv](results/curvature.csv) | Global bound and starting eigenvalues |
| [reference_solutions.csv](results/reference_solutions.csv) | Newton references, independent checks and missing finite optimum |
| [predictions.csv](results/predictions.csv) | Per-observation final probabilities and default-threshold labels for each run |
| [threshold_sweep.csv](results/threshold_sweep.csv) | Confusion counts and probability metrics at three thresholds |
| [dataset_overlap.csv](results/dataset_overlap.csv) and [dataset_separable.csv](results/dataset_separable.csv) | Fixed observations |
| [run_metadata.json](results/run_metadata.json) | Versions, settings, counts |
| [test_report.txt](results/test_report.txt) | Actual verification console output |
| [learning_rate_comparison.png](results/learning_rate_comparison.png) | Four unregularized overlap runs |
| [optimality_verification.png](results/optimality_verification.png) | Reference gaps and gradient norms |
| [decision_boundaries.png](results/decision_boundaries.png) | Probability fields and observed label groups |
| [separation_regularization.png](results/separation_regularization.png) | Separable BCE and weight norms |

CSV and JSON deliberately preserve machine-readable numeric precision; scientific notation in mathematical prose and the HTML UI is formatted with multiplication and superscripts.

### 8.3 Inspect reproduced output on Windows

Run the default study into `local_runs/`, then:

```powershell
$r = ".\local_runs\exp03_logistic_regression\verification"
(Import-Csv "$r\summary.csv").Count
(Import-Csv "$r\trajectories.csv").Count
(Import-Csv "$r\gradient_checks.csv").Count
(Import-Csv "$r\hessian_checks.csv").Count
Import-Csv "$r\summary.csv" | Format-Table run,final_bce,final_objective,accuracy,loss_increases
Import-Csv "$r\threshold_sweep.csv" | Format-Table threshold,tp,tn,fp,fn,precision,recall
Start-Process "$r\decision_boundaries.png"
```

Expected counts: 7, 1407, 24, 72. The stable configurations should reproduce the reference outcomes within floating-point tolerance. Compare qualitative aggressive behavior rather than demanding exact final digits.

### 8.4 Extended run

To explore separable weight growth over more updates:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp03_logistic_regression.logistic_regression --epochs 500 --output-dir local_runs/exp03_logistic_regression/extended
```

This generates 7 × 501 = 3,507 states. It does not modify reference files when the separate output directory is supplied.

---

## 9. Interactive laboratory

Open the [standalone browser laboratory](../../docs/exp03_logistic_regression/index.html).

1. Select **Overlapping labels**, **1 · Baseline**, and no ridge. Click **Step +1** and compare parameter values to Section 5.3.
2. Click **Run to 200**. The probability table should match the four observed group fractions; the accuracy is 75%.
3. Without retraining, move **Classification threshold** to 0.2, 0.5 and 0.8. Verify the confusion counts change while the loss, parameter values and number of updates remain unchanged.
4. Select rate 6 and run again. The loss reaches its optimum much earlier.
5. Select rate 20 and inspect the loss curve. The sufficient bound warning is not a claim that the run must diverge to infinity.
6. Select **Separable labels** with rate 1 and no penalty. Watch the norm keep growing even after accuracy reaches 100%.
7. Select ridge 0.1, reset and run. The norm approaches 1.633506 and accuracy remains 100%.
8. Compare the seven independently computed browser results with the Python summary. Scientific quantities use display notation such as $`1.21070\times10^{-11}`$, not raw exponent notation.

The browser calculation is independently implemented in JavaScript. The Node test checks the mathematical routines, button event handlers, threshold independence, numerical formatting and generated SVG coordinates using a lightweight DOM mock. Rendering and layout should additionally be checked in a real browser.

---

## 10. Source code and documentation

```text
experiments/exp03_logistic_regression/
├── README.md
├── __init__.py
├── logistic_regression.py
├── visualize.py
├── research/
│   ├── CODE_WALKTHROUGH.md
│   ├── RESEARCH_LOG.md
│   └── VERIFICATION.md
├── tests/
│   ├── __init__.py
│   ├── test_logistic_regression.py
│   └── browser_logic_test.js
└── results/
    ├── CSV and JSON evidence
    ├── four measured PNG figures
    └── test_report.txt
docs/exp03_logistic_regression/
└── index.html
```

- [Numerical implementation](logistic_regression.py)
- [Visualization code](visualize.py)
- [Python tests](tests/test_logistic_regression.py)
- [Browser logic test](tests/browser_logic_test.js)
- [Code walkthrough](research/CODE_WALKTHROUGH.md)
- [Research log](research/RESEARCH_LOG.md)
- [Verification report](research/VERIFICATION.md)

## 11. Extending the study

Next investigations could add a controlled noise mechanism, a larger synthetic or documented public dataset, a genuinely independent validation/test split, regularization selection and calibration analysis. Fit preprocessing on training data only. Compare iterations and wall-clock cost separately, against consistent baselines.

The next planned repository experiment is **neural network forward and backward propagation**. Logistic regression is the natural bridge: a single sigmoid unit with BCE already illustrates the chain-rule gradient used in more complex networks. The next study will derive and verify the propagation of derivatives through multiple layers.

[Back to the research index](../../README.md)
