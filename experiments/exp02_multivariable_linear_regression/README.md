# Mathematical AI from Scratch

## Experiment 02 — Multivariable Linear Regression: Matrix Algebra, Least Squares and Conditioning

> **A reproducible mathematical machine learning study.** Extend the two-parameter model of [Experiment 01](../exp01_gradient_descent/README.md) to three features and an intercept. Derive least squares in matrix form, examine the Hessian spectrum, predict gradient descent stability and verify the predictions numerically.

| Scope | Method | Evidence |
| :--- | :--- | :--- |
| Three features and an intercept | Vectorized full-batch gradient descent from scratch | 8 controlled runs × 121 states |
| Matrix algebra and differential calculus | Normal equations, SVD least squares, finite differences | 18 Python tests; independent browser logic test |
| Feature geometry and conditioning | Raw, standardized and whitened representations | 40 component-wise gradient checks, 5 solver comparisons |
| Rank deficiency | Duplicate-feature diagnostic and minimum-norm solution | CSV, JSON, four figures, interactive laboratory |

[Quick start](#1-quick-start) · [Mathematical foundations](#3-mathematical-foundations) · [Conditioning](#5-feature-scaling-and-whitening) · [Results](#7-results-and-analysis) · [Verification](#8-verification-and-reproducibility) · [Interactive laboratory](#9-interactive-laboratory) · [Code walkthrough](research/CODE_WALKTHROUGH.md)

![Measured loss curves for five feature representations](results/conditioning_comparison.png)

**Figure 1.** Actual numerical loss curves under each representation's analytically optimal worst-case constant learning rate. The plotting floor of $`10^{-30}`$ affects the chart only, not the recorded data.

> This investigation verifies established mathematical results on controlled, noiseless data. It is not a new optimization algorithm and does not establish performance on unseen data. The initial implementation and documentation were AI-assisted; readers should reproduce and independently examine the results.

---

## 1. Quick start

### 1.1 Requirements

| Requirement | Purpose |
| :--- | :--- |
| Python 3.12 | Execute the code and tests |
| NumPy 2.3.5 | Matrices, vectorized gradient and independent least-squares solver |
| Matplotlib 3.10.8 | Produce figures |
| Node.js 22 or later (optional) | Verify browser logic without a graphical browser |
| Modern browser | Explore the offline laboratory |

The shared dependencies are pinned in [requirements.txt](../../requirements.txt). No GPU, paid service, API key, backend server, scikit-learn or deep learning framework is needed.

### 1.2 Locate the repository

Clone the repository using its HTTPS URL from the GitHub **Code** menu, or download its ZIP and extract it. Run commands from the repository root, which contains `README.md`, `requirements.txt`, `experiments/` and `docs/`.

### 1.3 Install and verify the environment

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

Create the virtual environment once. Reuse the healthy environment from Experiment 01 if it already exists. On Windows, `py -3.12 -m venv .venv` selects Python 3.12 explicitly if installed. These commands use the local interpreter without modifying global Python packages or requiring shell activation.

### 1.4 Execute the automated tests

**Windows**

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp02_multivariable_linear_regression.tests.test_multivariable_linear_regression -v
```

**macOS / Linux**

```bash
./.venv/bin/python -m unittest experiments.exp02_multivariable_linear_regression.tests.test_multivariable_linear_regression -v
```

Expected final output (elapsed time varies):

```text
Ran 18 tests
OK
```

Run both experiments' Python suites from the root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
```

Optional JavaScript verification, identical on all supported systems:

```bash
node experiments/exp02_multivariable_linear_regression/tests/browser_logic_test.js
```

Expected: `Browser logic, numerical parity, controls, chart coordinates and textbook notation: PASS`.

### 1.5 Run and reproduce the reference experiment

**Windows**

```powershell
.\.venv\Scripts\python.exe -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --output-dir local_runs/exp02_multivariable_linear_regression/verification
Get-ChildItem .\local_runs\exp02_multivariable_linear_regression\verification
```

**macOS / Linux**

```bash
./.venv/bin/python -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --output-dir local_runs/exp02_multivariable_linear_regression/verification
ls local_runs/exp02_multivariable_linear_regression/verification
```

Expected output:

```text
Completed 8 runs, 968 recorded states and 40 gradient checks.
Analytical trajectories, numerical gradients and independent solvers: PASS
Evidence: <absolute output directory>
```

The default is 120 parameter updates. The optional `--epochs` flag accepts 1 to 500 updates; changing it changes the reported state count and outcomes. Use `local_runs/` for reproductions because Git ignores it; without `--output-dir`, the default is the experiment's `results/` directory, replacing its generated reference evidence.

### 1.6 Open the interactive laboratory

**Windows**

```powershell
Start-Process .\docs\exp02_multivariable_linear_regression\index.html
```

On macOS or Linux, open [the HTML file](../../docs/exp02_multivariable_linear_regression/index.html) in a browser using the file manager. The page runs directly from disk, independently of Python. If the repository is deployed through GitHub Pages with source `main` and folder `/docs`, navigate from the Pages hub to Experiment 02. GitHub's HTML source viewer is not the running laboratory.

---

## 2. Research question and experimental design

**Question:** Why can the same linear prediction problem converge at radically different rates when its features have different numerical representations?

In Experiment 01 the model used one feature. Multiple features introduce different directions of curvature and, when features are correlated, coupling between parameters. A single scalar learning rate must accommodate all directions.

Hypotheses tested:

1. Large differences in feature scale create an ill-conditioned Hessian, restricting the learning rate.
2. Standardization removes scale differences, but does not generally remove correlations.
3. Whitening a full-rank, centered feature matrix produces equal curvature in all directions and permits exact convergence in one ideal arithmetic step for this quadratic.
4. An update rate at the exact stability boundary may preserve an oscillating error component; above it that component grows.
5. A rank-deficient design can produce identical predictions with different parameter vectors.

### 2.1 Controlled data

There are eight observations, three features and an intercept. Define three mutually orthogonal centered column vectors:

```math
\begin{aligned}
\mathbf{u}&=(-1,-1,-1,-1,1,1,1,1)^T,\\
\mathbf{v}&=(-1,-1,1,1,-1,-1,1,1)^T,\\
\mathbf{z}&=(-1,1,-1,1,-1,1,-1,1)^T.
\end{aligned}
```

Each has squared length 8 and the inner product of any two distinct vectors is zero. For example:

```math
\mathbf{u}^T\mathbf{v}
=1+1-1-1-1-1+1+1=0.
```

Construct the feature matrix:

```math
X_\rho=
\begin{bmatrix}
\mathbf{u} & 10\mathbf{v} & 0.1\left(\rho\mathbf{u}+\sqrt{1-\rho^2}\,\mathbf{z}\right)
\end{bmatrix}.
```

Two geometries are used: $`\rho=0`$ (orthogonal) and $`\rho=0.95`$ (correlated). The feature standard deviations are $`1,10,0.1`$ in either case. The first and third standardized features have correlation $`\rho`$ because of orthogonality.

Targets are constructed without noise:

```math
y_i=1.5+2x_{i1}-0.8x_{i2}+5x_{i3}.
```

For the orthogonal geometry, the observations are:

| Observation | Feature 1 | Feature 2 | Feature 3 | Target |
| :---: | ---: | ---: | ---: | ---: |
| 1 | −1 | −10 | −0.1 | 7 |
| 2 | −1 | −10 | 0.1 | 8 |
| 3 | −1 | 10 | −0.1 | −9 |
| 4 | −1 | 10 | 0.1 | −8 |
| 5 | 1 | −10 | −0.1 | 11 |
| 6 | 1 | −10 | 0.1 | 12 |
| 7 | 1 | 10 | −0.1 | −5 |
| 8 | 1 | 10 | 0.1 | −4 |

The source of truth for both datasets is the executable [dataset construction](multivariable_linear_regression.py); the actual CSV exports are [orthogonal](results/dataset_orthogonal.csv) and [correlated](results/dataset_correlated.csv).

### 2.2 Variables and dimensions

| Symbol | Meaning | Dimensions |
| :--- | :--- | :--- |
| $`n`$ | Number of observations | 8 |
| $`p`$ | Number of features, excluding intercept | 3 |
| $`X`$ | Feature matrix | 8 × 3 |
| $`A=[\mathbf{1}\;\;X]`$ | Augmented design matrix | 8 × 4 |
| $`\boldsymbol{\theta}`$ | Intercept and coefficient vector | 4 × 1 |
| $`\mathbf{y}`$ | Observed target vector | 8 × 1 |
| $`\widehat{\mathbf{y}}`$ | Prediction vector | 8 × 1 |
| $`\mathbf{r}`$ | Residual vector (prediction minus target) | 8 × 1 |
| $`H`$ | Hessian of MSE | 4 × 4 |

---

## 3. Mathematical foundations

### 3.1 From one feature to multiple features

Experiment 01 used $`\widehat y=wx+b`$. With three features, prediction becomes:

```math
\widehat y_i=b+w_1x_{i1}+w_2x_{i2}+w_3x_{i3}.
```

Use the intercept as the first parameter and append a column of ones:

```math
A=
\begin{bmatrix}
1 & x_{11} & x_{12} & x_{13}\\
1 & x_{21} & x_{22} & x_{23}\\
\vdots & \vdots & \vdots & \vdots\\
1 & x_{n1} & x_{n2} & x_{n3}
\end{bmatrix},
\qquad
\boldsymbol{\theta}=
\begin{bmatrix}b\\w_1\\w_2\\w_3\end{bmatrix}.
```

Matrix multiplication is row-by-column multiplication. The first row of the prediction vector is the dot product of the first row of the design and the parameter vector:

```math
\begin{aligned}
\widehat{\mathbf y}&=A\boldsymbol{\theta}\\
&=
\begin{bmatrix}
b+w_1x_{11}+w_2x_{12}+w_3x_{13}\\
b+w_1x_{21}+w_2x_{22}+w_3x_{23}\\
\vdots\\
b+w_1x_{n1}+w_2x_{n2}+w_3x_{n3}
\end{bmatrix}.
\end{aligned}
```

### 3.2 Mean squared error

The objective is the mean of the squared residuals, not half the mean:

```math
\begin{aligned}
r_i&=\widehat y_i-y_i,\\
L(\boldsymbol{\theta})&=\frac{1}{n}\sum_{i=1}^{n}r_i^2
=\frac{1}{n}\sum_{i=1}^{n}\left(b+\sum_{j=1}^{p}w_jx_{ij}-y_i\right)^2.
\end{aligned}
```

For a column vector, the squared Euclidean norm equals its transpose times itself:

```math
\mathbf r=A\boldsymbol{\theta}-\mathbf y,\qquad
\boxed{L(\boldsymbol{\theta})=\frac{1}{n}
(A\boldsymbol{\theta}-\mathbf y)^T(A\boldsymbol{\theta}-\mathbf y)}
```

### 3.3 Partial differentiation in scalar form

For one observation write $`\ell_i=r_i^2`$. While differentiating with respect to $`w_j`$, all feature values, the target, the intercept and the other coefficients are held constant.

```math
\begin{aligned}
\frac{\partial r_i}{\partial w_j}
&=\frac{\partial}{\partial w_j}
\left(b+\sum_{k=1}^{p}w_kx_{ik}-y_i\right)\\
&=0+0+\cdots+x_{ij}+\cdots+0-0\\
&=x_{ij}.
\end{aligned}
```

The feature value is a constant multiplier; it is not replaced by zero. By the chain rule:

```math
\begin{aligned}
\frac{\partial \ell_i}{\partial w_j}
&=\frac{d\ell_i}{dr_i}\frac{\partial r_i}{\partial w_j}\\
&=2r_i x_{ij}.
\end{aligned}
```

Average across observations:

```math
\boxed{\frac{\partial L}{\partial w_j}
=\frac{2}{n}\sum_{i=1}^{n}x_{ij}r_i}
```

For the intercept, its coefficient in every design row is one:

```math
\frac{\partial r_i}{\partial b}=1,\qquad
\boxed{\frac{\partial L}{\partial b}=\frac{2}{n}\sum_{i=1}^{n}r_i}
```

### 3.4 Assembling the gradient as a matrix product

Combine the four scalar equations into a column vector:

```math
\nabla_{\boldsymbol{\theta}}L=
\frac{2}{n}
\begin{bmatrix}
\sum_{i=1}^{n}r_i\\
\sum_{i=1}^{n}x_{i1}r_i\\
\sum_{i=1}^{n}x_{i2}r_i\\
\sum_{i=1}^{n}x_{i3}r_i
\end{bmatrix}.
```

The transpose $`A^T`$ has four rows. Its product with the residual vector performs exactly those four sums:

```math
\boxed{\nabla_{\boldsymbol{\theta}}L
=\frac{2}{n}A^T(A\boldsymbol{\theta}-\mathbf y)}
```

Dimension check:

```math
(4\times 8)(8\times 1)=4\times 1.
```

This is the expression implemented by NumPy, without automatic differentiation.

### 3.5 Independent derivation using quadratic expansion

Expand the matrix loss:

```math
\begin{aligned}
nL
&=\boldsymbol{\theta}^TA^TA\boldsymbol{\theta}
-\boldsymbol{\theta}^TA^T\mathbf y
-\mathbf y^TA\boldsymbol{\theta}+\mathbf y^T\mathbf y\\
&=\boldsymbol{\theta}^TA^TA\boldsymbol{\theta}
-2\boldsymbol{\theta}^TA^T\mathbf y+\mathbf y^T\mathbf y.
\end{aligned}
```

The two middle scalars are transposes of one another and are therefore equal. Let $`M=A^TA`$; this is symmetric. Component-wise,

```math
\frac{\partial}{\partial\theta_k}
\left(\sum_{i=1}^{p+1}\sum_{j=1}^{p+1}\theta_iM_{ij}\theta_j\right)
=\sum_j M_{kj}\theta_j+\sum_i\theta_iM_{ik}
=2(M\boldsymbol{\theta})_k.
```

The final term is independent of the parameters. Thus the same gradient follows:

```math
\nabla L=\frac{1}{n}(2A^TA\boldsymbol{\theta}-2A^T\mathbf y).
```

### 3.6 The Hessian and convexity

Differentiate every gradient component with respect to every parameter:

```math
H_{jk}=\frac{\partial^2 L}{\partial\theta_j\partial\theta_k}
=\frac{2}{n}\sum_{i=1}^{n}A_{ij}A_{ik},
\qquad
\boxed{H=\frac{2}{n}A^TA}.
```

Indices here refer to design columns, including the intercept. For any nonzero vector $`\mathbf v`$,

```math
\mathbf v^TH\mathbf v=\frac{2}{n}\|A\mathbf v\|_2^2\geq 0.
```

Therefore the Hessian is positive semidefinite. If the design has full column rank, equality is possible only for the zero vector, so it is positive definite. The quadratic is then strictly convex and has a unique minimizer.

---

## 4. Least squares and gradient descent

### 4.1 Stationary point and normal equations

Set the gradient to the zero vector:

```math
\begin{aligned}
\frac{2}{n}A^T(A\boldsymbol{\theta}_*-\mathbf y)&=\mathbf 0\\
A^TA\boldsymbol{\theta}_*&=A^T\mathbf y.
\end{aligned}
```

For full column rank:

```math
\boxed{\boldsymbol{\theta}_*=(A^TA)^{-1}A^T\mathbf y}.
```

This is a mathematical expression, not an instruction to explicitly form an inverse in code. The implementation solves the linear system with `numpy.linalg.solve`. Forming normal equations squares the design condition number, so this solver is educational; the independent SVD-based least-squares reference is generally preferable on ill-conditioned problems.

### 4.2 Independent singular value decomposition reference

For a full-column-rank design, the reduced singular value decomposition is

```math
A=U\Sigma V^T,\qquad
A^+=V\Sigma^{-1}U^T.
```

The least-squares solution is $`\boldsymbol{\theta}_*=A^+\mathbf y`$. For rank-deficient matrices, the pseudoinverse uses the reciprocal of retained nonzero singular values and zero for discarded singular values. This produces the minimum Euclidean norm least-squares solution. The reference uses `numpy.linalg.lstsq` with `rcond=None`, which applies a numerical rank threshold. The rank and recovered parameters are checked separately.

### 4.3 Why subtract the gradient?

For a small displacement $`\Delta\boldsymbol{\theta}`$, the first-order approximation is

```math
L(\boldsymbol{\theta}+\Delta\boldsymbol{\theta})
\approx L(\boldsymbol{\theta})+\nabla L(\boldsymbol{\theta})^T\Delta\boldsymbol{\theta}.
```

Choose $`\Delta\boldsymbol{\theta}=-\eta\nabla L`$ for positive learning rate $`\eta`$. The change in this first-order approximation is $`-\eta\|\nabla L\|_2^2`$, which is negative unless the gradient is zero. For the quadratic, the second-order term is exact:

```math
\Delta L=-\eta\|\mathbf g\|_2^2
+\frac{\eta^2}{2}\mathbf g^TH\mathbf g,
\qquad \mathbf g=\nabla L.
```

This motivates the update and explains why a sufficiently large rate can increase loss:

```math
\boxed{\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_t
-\eta\frac{2}{n}A^T(A\boldsymbol{\theta}_t-\mathbf y)}.
```

All four components are updated simultaneously using the old parameter vector.

### 4.4 Worked numerical example: the first update

Use the orthogonal raw design. Its feature means are zero, and distinct feature columns are orthogonal. Hence:

```math
A^TA=
\begin{bmatrix}
8&0&0&0\\
0&8&0&0\\
0&0&800&0\\
0&0&0&0.08
\end{bmatrix},\qquad
H=
\begin{bmatrix}
2&0&0&0\\
0&2&0&0\\
0&0&200&0\\
0&0&0&0.02
\end{bmatrix}.
```

The true vector is $`\boldsymbol{\theta}_*=(1.5,2,-0.8,5)^T`$. Since $`\mathbf y=A\boldsymbol{\theta}_*`$, at initialization:

```math
\begin{aligned}
A^T\mathbf y&=A^TA\boldsymbol{\theta}_*
=\begin{bmatrix}12\\16\\-640\\0.4\end{bmatrix},\\
\mathbf g_0&=-\frac{2}{8}A^T\mathbf y
=\begin{bmatrix}-3\\-4\\160\\-0.1\end{bmatrix}.
\end{aligned}
```

For illustration choose $`\eta=0.005`$ (a stable rate, different from the optimal-rate reference runs). Then

```math
\boldsymbol{\theta}_1=
\begin{bmatrix}0\\0\\0\\0\end{bmatrix}
-0.005\begin{bmatrix}-3\\-4\\160\\-0.1\end{bmatrix}
=\begin{bmatrix}0.015\\0.02\\-0.8\\0.0005\end{bmatrix}.
```

The loss is computed from the true-parameter error using orthogonality:

```math
\begin{aligned}
L(\boldsymbol{\theta}_0)&=1.5^2+2^2+100(0.8)^2+0.01(5)^2=70.5,\\
L(\boldsymbol{\theta}_1)
&=(0.015-1.5)^2+(0.02-2)^2\\
&\quad+100(-0.8+0.8)^2+0.01(0.0005-5)^2\\
&=6.3755750025.
\end{aligned}
```

The second weight reaches its optimum in one update, while the third barely moves. This is the curvature imbalance the experiment explains.

### 4.5 Exact trajectory in eigen-directions

Let $`\mathbf e_t=\boldsymbol{\theta}_t-\boldsymbol{\theta}_*`$. From the normal equations:

```math
\nabla L(\boldsymbol{\theta}_t)=H\mathbf e_t.
```

Subtract the optimum from the update:

```math
\mathbf e_{t+1}=(I-\eta H)\mathbf e_t.
```

A real symmetric positive-definite Hessian admits an orthogonal eigendecomposition:

```math
H=Q\Lambda Q^T,\qquad
\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_{p+1}),\quad Q^TQ=I.
```

If $`\mathbf c_t=Q^T\mathbf e_t`$, then each transformed error component evolves independently:

```math
c_{t+1,j}=(1-\eta\lambda_j)c_{t,j},\qquad
c_{t,j}=(1-\eta\lambda_j)^t c_{0,j}.
```

Consequently:

```math
\boxed{\boldsymbol{\theta}_t=\boldsymbol{\theta}_*+
Q\operatorname{diag}\!\left((1-\eta\lambda_j)^t\right)Q^T
(\boldsymbol{\theta}_0-\boldsymbol{\theta}_*)}.
```

This closed-form trajectory is evaluated independently from the iterative updates; its optimum is obtained via the SVD least-squares solver.

### 4.6 Stability and the best worst-case constant rate

Convergence from every initialization requires all mode multipliers to have magnitude less than one:

```math
\begin{aligned}
|1-\eta\lambda_j|&<1\\
-1<1-\eta\lambda_j&<1\\
0<\eta\lambda_j&<2.
\end{aligned}
```

For a positive-definite Hessian:

```math
\boxed{0<\eta<\frac{2}{\lambda_{\max}}}.
```

At equality the largest-eigenvalue mode has multiplier −1; a nonzero error in that direction alternates in sign without decaying. Above the limit it grows, provided that direction has nonzero initial error. The spectral radius is

```math
r(\eta)=\max_j|1-\eta\lambda_j|.
```

Choose a rate to minimize the worst-case multiplier by balancing the extreme eigen-directions:

```math
\begin{aligned}
1-\eta_*\lambda_{\min}&=-(1-\eta_*\lambda_{\max})\\
2&=\eta_*(\lambda_{\min}+\lambda_{\max})\\
\boxed{\eta_*=\frac{2}{\lambda_{\min}+\lambda_{\max}}}.
\end{aligned}
```

With the spectral condition number $`\kappa(H)=\lambda_{\max}/\lambda_{\min}`$,

```math
\boxed{r(\eta_*)=\frac{\kappa(H)-1}{\kappa(H)+1}}.
```

This is the best worst-case contraction in parameter error for fixed-rate gradient descent; it need not minimize finite-step loss for a particular initialization, as the results demonstrate.

---

## 5. Feature scaling and whitening

### 5.1 Unscaled feature matrix

In the orthogonal raw case, the four eigenvalues are $`0.02,2,2,200`$. Therefore:

```math
\kappa(H)=\frac{200}{0.02}=10\,000,\qquad
\eta_{\max}=\frac{2}{200}=0.01.
```

An update rate small enough for the steepest direction moves very slowly along the flattest direction.

### 5.2 Standardization

For a feature column, compute its population mean and standard deviation:

```math
\mu_j=\frac{1}{n}\sum_{i=1}^n x_{ij},\qquad
s_j=\sqrt{\frac{1}{n}\sum_{i=1}^n(x_{ij}-\mu_j)^2}.
```

With $`D=\operatorname{diag}(s_1,\ldots,s_p)`$:

```math
Z=(X-\mathbf 1\boldsymbol{\mu}^T)D^{-1}.
```

The intercept column remains ones; it is not standardized. Constant features make the corresponding scale zero and are rejected by this implementation.

For orthogonal centered features, $`Z^TZ/n=I`$. For correlated features the standardized covariance is

```math
C=\frac{1}{n}Z^TZ=
\begin{bmatrix}
1&0&0.95\\
0&1&0\\
0.95&0&1
\end{bmatrix}.
```

In the standardized correlated case, feature directions (1,0,1) and (1,0,−1) have covariance eigenvalues $`1+\rho=1.95`$ and $`1-\rho=0.05`$. The intercept and second feature contribute eigenvalues 2 to the MSE Hessian, so its spectrum is:

```math
\operatorname{eig}(H)=\{0.1,2,2,3.9\},\qquad
\kappa(H)=\frac{3.9}{0.1}=39.
```

Standardization reduces the scale disparity but retains the first/third feature correlation.

### 5.3 Whitening

For positive-definite standardized covariance $`C=VSV^T`$, define its symmetric inverse square root:

```math
W=VS^{-1/2}V^T,\qquad
Z_{\mathrm{white}}=ZW.
```

Verify covariance algebraically (the constructed whitening matrix is symmetric):

```math
\begin{aligned}
\frac{1}{n}Z_{\mathrm{white}}^TZ_{\mathrm{white}}
&=W^TCW\\
&=VS^{-1/2}V^T(VSV^T)VS^{-1/2}V^T\\
&=VIV^T=I.
\end{aligned}
```

Because the features remain centered and the intercept is separate:

```math
H_{\mathrm{white}}=2I_{4},\quad
\kappa(H_{\mathrm{white}})=1,\quad
\eta_*=\frac{1}{2}.
```

At this rate the error recurrence becomes zero in exact arithmetic:

```math
\mathbf e_1=(I-\tfrac12\cdot 2I)\mathbf e_0=\mathbf 0.
```

This is a special property of the full-rank quadratic with exactly whitened features, not a claim that arbitrary AI models train in one step. Whitening itself has computational cost and may amplify noise or require regularization when eigenvalues are small.

### 5.4 Recovering interpretable coefficients

The transformed model uses intercept $`b_z`$ and coefficients $`\mathbf w_z`$:

```math
\begin{aligned}
\widehat{\mathbf y}
&=b_z\mathbf 1+(X-\mathbf 1\boldsymbol{\mu}^T)D^{-1}W\mathbf w_z\\
&=X(D^{-1}W\mathbf w_z)+\mathbf 1(b_z-\boldsymbol{\mu}^TD^{-1}W\mathbf w_z).
\end{aligned}
```

Therefore:

```math
\boxed{
\mathbf w_{\mathrm{raw}}=D^{-1}W\mathbf w_z,\qquad
b_{\mathrm{raw}}=b_z-\boldsymbol{\mu}^T\mathbf w_{\mathrm{raw}}
}.
```

For standardization use $`W=I`$; for raw features use $`D=I,\ W=I,\ \boldsymbol{\mu}=\mathbf 0`$. Every result reports coefficients in the original basis so the representations can be compared fairly. In real applications, fit transformations on training data only; using the whole toy dataset here is intentional for a deterministic optimization study.

![Measured Hessian spectra and condition numbers](results/hessian_spectrum.png)

**Figure 2.** Eigenvalues of each actual design Hessian and their condition numbers. Both vertical axes are logarithmic.

---

## 6. Experimental protocol and validation

### 6.1 Fixed conditions

| Controlled quantity | Setting |
| :--- | :--- |
| Dataset | Eight deterministic points per geometry |
| Model | Three coefficients and one intercept |
| Initialization | All four parameters zero |
| Loss | Mean squared error |
| Update method | Full-batch gradient descent |
| Updates per run | 120 (121 states including initialization) |
| Primary comparison | Best worst-case constant rate per representation |
| Boundary runs | 90%, 100% and 105% of correlated standardized stability limit |
| Target loss | $`10^{-6}`$ |
| Total | 8 runs; 968 states |

Within a geometry, raw, standardized and whitened feature representations preserve the targets and hypothesis class. The rates are representation-specific rather than numerically identical. Comparing the two different geometries also changes the constructed feature and target values, so within-geometry comparisons are the primary evidence.

### 6.2 Central-difference gradient checking

For each parameter, evaluate two independent loss calls with a small perturbation along basis direction $`\mathbf e_j`$:

```math
g_j^{\mathrm{FD}}=
\frac{L(\boldsymbol{\theta}+\varepsilon\mathbf e_j)
-L(\boldsymbol{\theta}-\varepsilon\mathbf e_j)}{2\varepsilon},
\qquad \varepsilon=10^{-5}.
```

Use five designs and two probe points (zero vector and $`(0.3,-0.7,0.2,1.1)^T`$), with four components each:

```math
5\times 2\times 4=40 \text{ component checks}.
```

The absolute difference must be below $`10^{-6}`$. Small differences arise from rounding and subtraction of nearby floating-point values.

### 6.3 Analytical trajectory and solver checks

At every recorded state compare the iterative parameter vector with the analytical eigen-recurrence. The scale-aware error is

```math
\delta_t=
\frac{\|\boldsymbol{\theta}_t^{\mathrm{iter}}-\boldsymbol{\theta}_t^{\mathrm{exact}}\|_\infty}
{\max(1,\|\boldsymbol{\theta}_t^{\mathrm{exact}}\|_\infty)}.
```

Require $`\max_t\delta_t\leq 2\times10^{-8}`$. This normwise check handles growing trajectories; it is not a componentwise relative-error claim. The solution from normal equations and the independent SVD reference must recover each original-scale parameter within $`10^{-8}`$. The CSV stores absolute errors as well as scaled errors.

---

## 7. Results and analysis

### 7.1 Hessian spectrum

Actual Python results, rounded for readability:

| Geometry / representation | Eigenvalues (ascending) | Condition number | Stability limit | Best constant rate |
| :--- | :--- | ---: | ---: | ---: |
| Orthogonal / raw | $`0.02,\ 2,\ 2,\ 200`$ | 10,000 | 0.01 | 0.009999 |
| Orthogonal / standardized | $`2,\ 2,\ 2,\ 2`$ | 1 | 1 | 0.5 |
| Correlated / raw | $`0.001933,\ 2,\ 2.018067,\ 200`$ | 103,490.64 | 0.01 | 0.00999990 |
| Correlated / standardized | $`0.1,\ 2,\ 2,\ 3.9`$ | 39 | 0.512821 | 0.5 |
| Correlated / whitened | $`2,\ 2,\ 2,\ 2`$ | 1 | 1 | 0.5 |

The raw correlated design's smallest eigenvalue is near $`1.93254\times10^{-3}`$. Its high condition number predicts much slower worst-case contraction.

### 7.2 Measured loss after 120 updates

The em dash means the target was not reached during the 120 updates. These are measured values, not theoretical values substituted into the table.

| Geometry / representation | Rate selection | Initial MSE | Final MSE | First update at or below $`10^{-6}`$ |
| :--- | :--- | ---: | ---: | ---: |
| Orthogonal / raw | Best constant | 70.5 | 61.287863 | — |
| Orthogonal / standardized | Best constant | 70.5 | 0 | 1 |
| Correlated / raw | Best constant | 72.4 | 63.789497 | — |
| Correlated / standardized | Best constant | 72.4 | $`2.77039\times10^{-5}`$ | — |
| Correlated / whitened | Best constant | 72.4 | $`1.01073\times10^{-30}`$ | 1 |
| Correlated / standardized | 90% of limit | 72.4 | $`6.68225\times10^{-7}`$ | 116 |
| Correlated / standardized | Exact limit | 72.4 | 6.093750 | — |
| Correlated / standardized | 105% of limit | 72.4 | $`5.23756\times10^{10}`$ | — |

Zero for the orthogonal standardized case is an exact measured floating-point zero in this reference run. The whitened case's near-zero loss is numerical rounding. Small numerical differences across platforms are expected.

The 90%-of-limit rate outperforms the worst-case-optimal rate in final loss for this initialization: the best worst-case contraction balances all directions, while actual finite-step loss depends on the initial projection and eigenvalue weighting. It does not contradict the spectral formula.

### 7.3 Original-scale estimates

| Geometry / representation (best constant rate) | Intercept | Weight 1 | Weight 2 | Weight 3 |
| :--- | ---: | ---: | ---: | ---: |
| True parameters | 1.5 | 2 | −0.8 | 5 |
| Orthogonal / raw | 1.367161 | 1.822881 | −0.018971 | 0.118571 |
| Orthogonal / standardized | 1.5 | 2 | −0.8 | 5 |
| Correlated / raw | 1.367190 | 2.239766 | −0.001853 | 0.224125 |
| Correlated / standardized | 1.5 | 1.995755 | −0.8 | 4.989388 |
| Correlated / whitened | 1.5 | 2 | −0.8 | 5 |

![Measured original-scale coefficient recovery](results/coefficient_recovery.png)

**Figure 3.** Coefficients are mapped back to the raw feature coordinate system before plotting. Dashed lines mark the known coefficients.

### 7.4 Stability boundary

For the correlated standardized design, $`\lambda_{\max}=3.9`$ and the stability limit is $`2/3.9`$. At 90% of the limit the steepest-mode multiplier is −0.8, at the exact limit it is −1, and at 105% it is −1.1.

```math
\begin{aligned}
1-(0.9\times 2/3.9)(3.9)&=-0.8,\\
1-(2/3.9)(3.9)&=-1,\\
1-(1.05\times 2/3.9)(3.9)&=-1.1.
\end{aligned}
```

![Measured stability boundary comparison](results/stability_boundary.png)

**Figure 4.** Actual loss curves distinguish convergent, boundary-oscillatory and divergent updates. The boundary loss remains nonzero because the initialized error has a nonzero component along the steepest direction.

### 7.5 Rank deficiency and non-identifiability

Duplicate the first feature as an additional column. The resulting design has five columns but rank four. Let

```math
A_{\mathrm{dup}}=[\mathbf 1\;\; \mathbf x_1\;\;\mathbf x_2\;\;\mathbf x_3\;\;\mathbf x_1].
```

A nonzero null vector is

```math
\mathbf v=(0,1,0,0,-1)^T,\qquad A_{\mathrm{dup}}\mathbf v=\mathbf 0.
```

For every scalar $`c`$, the predictions of $`\boldsymbol{\theta}`$ and $`\boldsymbol{\theta}+c\mathbf v`$ are identical. The SVD solution splits the combined first-feature coefficient evenly between duplicate columns:

```math
\boldsymbol{\theta}_{\min}=
\begin{bmatrix}1.5\\1\\-0.8\\5\\1\end{bmatrix},
\qquad
\boldsymbol{\theta}_{\mathrm{alt}}=
\boldsymbol{\theta}_{\min}+3\mathbf v=
\begin{bmatrix}1.5\\4\\-0.8\\5\\-2\end{bmatrix}.
```

Both predict the same targets, up to numerical rounding. The measured minimum-norm and alternative losses are approximately $`3.15544\times10^{-30}`$. The normal-equation implementation rejects the rank-deficient input rather than claiming a unique solution. See [the actual diagnostic](results/rank_deficient.json).

### 7.6 Observations and limitations

- Scaling changes the numerical path of gradient descent without changing the representable linear predictions, provided the transformation is invertible.
- In this controlled setting, removing both scale imbalance and first/third feature correlation reduces the Hessian condition number to one.
- Whitening requires an eigendecomposition and full-rank covariance in this example; the total computational cost was not benchmarked.
- The experiment uses eight synthetic, noise-free observations. There is no validation/test split, generalization metric, runtime speedup measurement or claim of superiority on realistic ML workloads.
- Real neural networks often have nonconstant, non-positive-definite Hessians. These quadratic convergence guarantees are explanatory foundations, not universal neural-network guarantees.

---

## 8. Verification and reproducibility

### 8.1 Reference verification summary

| Check | Reference outcome | Acceptance |
| :--- | :--- | :--- |
| Automated Python tests | 18 passed | All pass |
| Independent browser logic | Passed | Numerical parity and control checks |
| Numerical gradients | Maximum difference $`1.55446\times10^{-9}`$ | Below $`10^{-6}`$ |
| All 968 recorded states | Maximum scaled error $`5.09819\times10^{-14}`$ | At most $`2\times10^{-8}`$ |
| Normal-equation raw parameter recovery | Max error $`1.77636\times10^{-14}`$ | Below $`10^{-8}`$ |
| SVD raw parameter recovery | Max error $`1.74794\times10^{-12}`$ | Below $`10^{-8}`$ |
| Duplicate-column rank diagnostic | Rank 4, 5 columns; equivalent predictions | Nonunique coefficients recognized |

The values are from the reference run. Small differences may occur due to different floating-point libraries, platforms and hardware. See [verification report](research/VERIFICATION.md) and [test output](results/test_report.txt).

### 8.2 Evidence file inventory

| File | What to inspect |
| :--- | :--- |
| [summary.csv](results/summary.csv) | Eight run summaries, rates, final loss, recovered coefficients and first threshold crossings |
| [trajectories.csv](results/trajectories.csv) | All 968 states, transformed and raw parameters, loss, analytical errors |
| [geometry.csv](results/geometry.csv) | Five spectra, condition numbers, rate bounds |
| [gradient_checks.csv](results/gradient_checks.csv) | 40 analytical versus numerical gradient components |
| [solver_checks.csv](results/solver_checks.csv) | Five independent solver comparisons |
| [dataset_orthogonal.csv](results/dataset_orthogonal.csv) and [dataset_correlated.csv](results/dataset_correlated.csv) | Original data |
| [rank_deficient.json](results/rank_deficient.json) | Minimum-norm and equivalent alternative solution |
| [run_metadata.json](results/run_metadata.json) | Configuration and numerical library version |
| [test_report.txt](results/test_report.txt) | Recorded automated verification console output |
| [conditioning_comparison.png](results/conditioning_comparison.png), [hessian_spectrum.png](results/hessian_spectrum.png), [stability_boundary.png](results/stability_boundary.png), [coefficient_recovery.png](results/coefficient_recovery.png) | Four measured figures |

CSV and JSON intentionally retain machine-readable numbers, including exponent notation where the serialization uses it. In explanatory prose, tables and the HTML laboratory, scientific quantities are presented in textbook notation.

### 8.3 Inspect reproduced data

After running the default experiment, use PowerShell to examine the output without changing the committed results:

```powershell
$results = ".\local_runs\exp02_multivariable_linear_regression\verification"
(Import-Csv "$results\summary.csv").Count
(Import-Csv "$results\trajectories.csv").Count
(Import-Csv "$results\gradient_checks.csv").Count
Import-Csv "$results\geometry.csv" | Format-Table geometry, representation, condition_number, eta_bound
Get-Content "$results\rank_deficient.json"
Start-Process "$results\conditioning_comparison.png"
```

Expected counts: 8, 968, 40. The `geometry.csv` results should match Section 7.1 within rounding. To examine a single run, filter `trajectories.csv` by geometry, representation and rate; update zero must precede update one.

For an alternate run:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --epochs 200 --output-dir local_runs/exp02_multivariable_linear_regression/longer_run
```

This produces 8 runs × 201 recorded states = 1,608 states. It does not overwrite the default recorded reference.

---

## 9. Interactive laboratory

Open the [offline browser laboratory](../../docs/exp02_multivariable_linear_regression/index.html).

1. Choose **Orthogonal · raw** and the best constant learning rate. Use **Step +10** repeatedly; notice the slow loss reduction.
2. Switch to **Orthogonal · standardized**. Select **Step +1**: the loss becomes zero or approximately zero, and all four original-scale parameters reach their targets.
3. Choose **Correlated · standardized**. Inspect the Hessian matrix; its off-diagonal feature entries encode the remaining correlation. The condition number is 39.
4. Switch to **Correlated · whitened**. One best-rate update recovers the known coefficients within numerical precision.
5. Return to **Correlated · standardized** and compare the exact stability limit with 105% of the limit. Watch the persistent versus growing error.
6. Inspect the independently computed comparison table and original data/prediction table. Numeric quantities such as $`9.39417\times10^{-12}`$ are rendered with a multiplication sign and superscript, not raw exponent notation.

The laboratory implements the same data, loss, transform and update rules independently in JavaScript, including a symmetric Jacobi eigensolver. Its automated Node test checks mathematical parity and DOM logic in a mocked document; it is not a full browser rendering test. Actual numeric floors can differ from Python because of floating-point order.

---

## 10. Source code and research documentation

```text
experiments/exp02_multivariable_linear_regression/
├── README.md
├── __init__.py
├── multivariable_linear_regression.py
├── visualize.py
├── tests/
│   ├── __init__.py
│   ├── test_multivariable_linear_regression.py
│   └── browser_logic_test.js
├── research/
│   ├── CODE_WALKTHROUGH.md
│   ├── RESEARCH_LOG.md
│   └── VERIFICATION.md
└── results/
    ├── CSV and JSON evidence
    ├── four measured PNG figures
    └── test_report.txt
docs/exp02_multivariable_linear_regression/
└── index.html
```

- [Numerical implementation](multivariable_linear_regression.py)
- [Visualization implementation](visualize.py)
- [Python tests](tests/test_multivariable_linear_regression.py)
- [Browser logic tests](tests/browser_logic_test.js)
- [Code walkthrough](research/CODE_WALKTHROUGH.md): equations mapped directly to functions.
- [Research log](research/RESEARCH_LOG.md): hypotheses, observations and next investigations.
- [Verification report](research/VERIFICATION.md): actual execution checks and limits.

## 11. Extending the experiment

A useful next investigation is to add controlled noise, vary feature correlation and dimensionality, and compare standardization, regularized whitening and ridge regression. Keep the dataset and evaluation protocol identical across methods within each comparison. Use independent held-out data for predictive evaluation, and report transformation time and optimization time separately. Do not infer a new algorithm solely from reproducing established convergence behavior.

The next planned study in this repository is logistic regression, where the loss is no longer a quadratic and the Hessian changes with the parameter vector. This provides a natural bridge from matrix-based regression to probabilistic classification and neural-network optimization.

[Back to the research index](../../README.md)
