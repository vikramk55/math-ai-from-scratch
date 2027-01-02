# Experiment 06 — Singular Value Decomposition and Dimensionality Reduction

[← Research collection](../../README.md) · [Interactive laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp06_svd_and_dimensionality_reduction/) · [Source code](svd_and_dimensionality_reduction.py) · [Code walkthrough](research/CODE_WALKTHROUGH.md)

> **A reproducible mathematical machine learning study.** Derive the singular value decomposition (SVD), the optimality of truncated SVD, and principal component analysis (PCA) from matrix algebra. Verify exact reconstruction error formulas, compare predictions with measured numerical results, investigate feature scaling, and study reconstruction quality versus factor storage.

| Scope | Method | Evidence |
| :--- | :--- | :--- |
| Matrix algebra | Thin SVD, eigendecomposition, orthogonality and rank | Known, deficient and repeated spectra |
| Low-rank approximation | Eckart–Young–Mirsky theorem; feasible column baseline | 20 matrix rank observations including image compression |
| Principal component analysis | Centering, covariance, variance maximization, projection | Three configurations; 12 PCA rank observations |
| Generalization hygiene | Train-only preprocessing; held-out projection | Two held-out observations |
| Compression | Deterministic synthetic grayscale field | 32 × 40 pixels; eight recorded ranks |
| Verification | Independent covariance and Gram eigendecompositions; JavaScript Jacobi solver | 115 numerical comparisons; 38 Python tests; 32 rank rows checked in browser logic |

This study verifies established mathematical results on deterministic synthetic inputs. It does not claim a new SVD algorithm, real-world compression performance or improved downstream prediction.

**Contents:** [Quick start](#1-quick-start) · [Research questions](#2-research-questions-and-setup) · [SVD foundations](#3-mathematical-foundations) · [Low-rank approximation](#4-optimal-low-rank-approximation) · [PCA](#5-principal-component-analysis) · [Experimental design](#6-experimental-design) · [Results](#7-results-and-analysis) · [Verification](#8-verification-and-reproducibility) · [Interactive lab](#9-interactive-laboratory) · [Repository layout](#10-repository-layout) · [Limitations](#11-limitations-and-next-steps)

## 1. Quick start

Run commands from the **repository root**, containing requirements.txt, experiments/ and docs/. Clone using HTTPS URL shown by GitHub's Code menu, or download and extract the complete repository. The experiment-specific archive is intended to be integrated into the existing project.

Python 3.12 is recommended. NumPy performs matrix arithmetic and stable LAPACK-backed decompositions; Matplotlib produces plots. No GPU, ML framework, remote service, API key or backend is required.

### Windows PowerShell

Create a virtual environment only if one is not already present:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Run the unit tests, deterministic experiments, figures and browser logic test:

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp06_svd_and_dimensionality_reduction.tests.test_svd_and_dimensionality_reduction -v
.\.venv\Scripts\python.exe -m experiments.exp06_svd_and_dimensionality_reduction.svd_and_dimensionality_reduction --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
.\.venv\Scripts\python.exe -m experiments.exp06_svd_and_dimensionality_reduction.visualize --evidence-dir local_runs/exp06_svd_and_dimensionality_reduction/verification --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
node experiments/exp06_svd_and_dimensionality_reduction/tests/browser_logic_test.js
Start-Process .\docs\exp06_svd_and_dimensionality_reduction\index.html
~~~

Expected terminal results:

~~~text
Ran 38 tests
OK
Completed 20 matrix ranks, 12 PCA ranks and 115 numerical checks.
SVD reconstruction, optimal rank errors and PCA covariance checks: PASS
Generated four evidence figures.
Browser logic, Python CSV parity (32 rank rows), controls, canvas, and textbook notation: PASS
~~~

The terminal also prints elapsed time and the local evidence directory. Node.js (22 recommended) is required only for the DOM/canvas-mock logic test, not for using the HTML laboratory.

### macOS / Linux

~~~bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest experiments.exp06_svd_and_dimensionality_reduction.tests.test_svd_and_dimensionality_reduction -v
./.venv/bin/python -m experiments.exp06_svd_and_dimensionality_reduction.svd_and_dimensionality_reduction --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
./.venv/bin/python -m experiments.exp06_svd_and_dimensionality_reduction.visualize --evidence-dir local_runs/exp06_svd_and_dimensionality_reduction/verification --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
node experiments/exp06_svd_and_dimensionality_reduction/tests/browser_logic_test.js
~~~

Open [the local HTML laboratory](../../docs/exp06_svd_and_dimensionality_reduction/index.html) in a browser. The figures in [results/](results/) are recorded reference evidence, not files to overwrite during reproduction.

## 2. Research questions and setup

1. How do eigenvalues and singular values describe a matrix transformation?
2. Why does retaining the largest singular values minimize reconstruction error among matrices constrained by rank?
3. How can PCA reduce features while retaining centered variance?
4. Why can standardizing data change principal directions?
5. When does low-rank approximation reduce the number of stored scalars?

### Mathematical predictions

- Known singular values must be recovered within numerical tolerance.
- Rank-constrained residuals will equal theoretical singular tails and will never increase with rank.
- The truncated SVD residual must not exceed that of a feasible rank-constrained comparator.
- PCA covariance eigenvalues equal the squared singular values of centered data divided by the sample degrees of freedom.
- Standardizing differently scaled features changes the optimization metric and explained variance spectrum.
- Factor storage eventually exceeds dense storage as the retained rank grows, despite improving fidelity.

## 3. Mathematical foundations

### 3.1 Vectors, norms and rank

A vector is a column of real values. A matrix represents a linear transformation. Let the input matrix have dimensions

```math
A\in\mathbb{R}^{m\times n},\qquad q=\min(m,n).
```

The transpose interchanges rows and columns. The Euclidean inner product of vectors is

```math
\mathbf{x}^{T}\mathbf{y}=\sum_{i=1}^{n}x_i y_i.
```

The Euclidean norm measures vector length:

```math
\lVert\mathbf{x}\rVert_2=\sqrt{\sum_{i=1}^{n}x_i^2}.
```

The Frobenius norm is the square root of the sum of all squared matrix entries:

```math
\lVert A\rVert_F=\sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n}a_{ij}^{2}}
=\sqrt{\mathrm{tr}(A^T A)}.
```

The rank is the number of independent column directions, equivalently the number of independent row directions. Rank is at most the smaller dimension. In exact arithmetic, it equals the number of strictly positive singular values; numerical rank requires a tolerance.

### 3.2 Eigenvalues and eigenvectors

An eigenvector is a nonzero vector whose direction is unchanged (up to sign) by a square matrix transformation, or is mapped to zero for eigenvalue zero:

```math
B\mathbf{v}=\lambda\mathbf{v},\qquad \mathbf{v}\ne\mathbf{0}.
```

The scalar is the eigenvalue. Rearrange:

```math
(B-\lambda I)\mathbf{v}=\mathbf{0}.
```

A nonzero solution requires a singular coefficient matrix:

```math
\det(B-\lambda I)=0.
```

Consider the symmetric example

```math
B=\begin{bmatrix}5&2\\2&5\end{bmatrix}.
```

The characteristic equation is

```math
\begin{aligned}
\det(B-\lambda I)
&=(5-\lambda)^2-4\\
&=\lambda^2-10\lambda+21\\
&=(\lambda-7)(\lambda-3)=0.
\end{aligned}
```

Therefore:

```math
\lambda_1=7,\quad \lambda_2=3,\qquad
\mathbf{v}_1=\frac{1}{\sqrt{2}}\begin{bmatrix}1\\1\end{bmatrix},
\quad
\mathbf{v}_2=\frac{1}{\sqrt{2}}\begin{bmatrix}1\\-1\end{bmatrix}.
```

The eigenvectors are orthogonal because their inner product is zero. Both have unit length. The real symmetric spectral theorem guarantees an orthonormal eigenbasis:

```math
B=Q\Lambda Q^T,\qquad Q^T Q=I.
```

### 3.3 Why a rectangular matrix has singular values

A rectangular matrix does not generally have ordinary eigenvalues. Its Gram matrix is square:

```math
G=A^TA\in\mathbb{R}^{n\times n}.
```

It is symmetric and positive semidefinite. For every vector,

```math
\mathbf{v}^T G\mathbf{v}
=\mathbf{v}^TA^TA\mathbf{v}
=(A\mathbf{v})^T(A\mathbf{v})
=\lVert A\mathbf{v}\rVert_2^2\ge 0.
```

If a unit eigenvector satisfies

```math
A^TA\mathbf{v}_i=\lambda_i\mathbf{v}_i,
```

multiplication on the left by its transpose shows

```math
\lambda_i=\lVert A\mathbf{v}_i\rVert_2^2\ge 0.
```

Define the singular value:

```math
\boxed{\sigma_i=\sqrt{\lambda_i}}.
```

For positive singular values, define the corresponding left singular vector:

```math
\boxed{\mathbf{u}_i=\frac{A\mathbf{v}_i}{\sigma_i}}.
```

Its norm is one:

```math
\lVert\mathbf{u}_i\rVert_2^2
=\frac{\mathbf{v}_i^TA^TA\mathbf{v}_i}{\sigma_i^2}
=\frac{\lambda_i}{\sigma_i^2}=1.
```

For two distinct orthonormal Gram eigenvectors with positive singular values,

```math
\mathbf{u}_i^T\mathbf{u}_j
=\frac{\mathbf{v}_i^TA^TA\mathbf{v}_j}{\sigma_i\sigma_j}
=\frac{\lambda_j}{\sigma_i\sigma_j}\mathbf{v}_i^T\mathbf{v}_j=0.
```

Even if eigenvalues repeat, an orthonormal basis can be chosen within the repeated eigenspace. If a singular value is zero, division by it is invalid; complete an orthonormal basis instead. In wide matrices there can also be additional Gram eigenvectors outside the thin factors.

### 3.4 Thin SVD and matrix reconstruction

Arrange singular values in descending order. The thin decomposition uses q, the smaller matrix dimension:

```math
\boxed{A=U\Sigma V^T}
```

```math
\begin{aligned}
U &\in \mathbb{R}^{m\times q},&
\Sigma&\in\mathbb{R}^{q\times q},&
V^T&\in\mathbb{R}^{q\times n},\\
U^TU&=I_q,& V^TV&=I_q,&
\sigma_1&\ge\sigma_2\ge\cdots\ge\sigma_q\ge0.
\end{aligned}
```

```math
\Sigma=\begin{bmatrix}
\sigma_1&0&\cdots&0\\
0&\sigma_2&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&\sigma_q
\end{bmatrix}.
```

Multiplying factors column by row yields a sum of rank-one matrices:

```math
\boxed{A=\sum_{i=1}^{q}\sigma_i\mathbf{u}_i\mathbf{v}_i^T}.
```

The vectors describe directions; the singular value measures the magnitude of a mode. Multiplying both singular vectors of a pair by minus one does not change their outer product.

### 3.5 Worked matrix with known spectrum

This example uses orthonormal factors:

```math
U=\frac12\begin{bmatrix}1&1&1\\1&-1&1\\1&1&-1\\1&-1&-1\end{bmatrix},
\qquad
V=\begin{bmatrix}0.6&-0.8&0\\0.8&0.6&0\\0&0&1\end{bmatrix},
\qquad
\Sigma=\begin{bmatrix}6&0&0\\0&3&0\\0&0&1\end{bmatrix}.
```

Because both sets of columns are orthonormal, the singular values of the constructed matrix are already known.

Perform matrix multiplication:

```math
A=U\Sigma V^T=
\begin{bmatrix}
0.6&3.3&0.5\\
3.0&1.5&0.5\\
0.6&3.3&-0.5\\
3.0&1.5&-0.5
\end{bmatrix}.
```

Check the first row and column by hand:

```math
a_{11}=\frac12(6)(0.6)+\frac12(3)(-0.8)+\frac12(1)(0)
=1.8-1.2=0.6.
```

The Gram matrix satisfies

```math
\begin{aligned}
A^TA&=V\Sigma U^TU\Sigma V^T\\
&=V\Sigma^2V^T\\
&=\begin{bmatrix}18.72&12.96&0\\12.96&26.28&0\\0&0&1\end{bmatrix}.
\end{aligned}
```

Its eigenvalues are 36, 9 and 1. Their square roots recover 6, 3 and 1.

### 3.6 Numerical conditioning

Python computes the decomposition with NumPy's direct SVD. Reconstruction, rank truncation, projection and the metrics are explicitly implemented here. Gram eigenvalues provide a separate check rather than the primary decomposition.

For a full-column-rank matrix,

```math
\kappa_2(A)=\frac{\sigma_1}{\sigma_q},
\qquad
\kappa_2(A^TA)=\kappa_2(A)^2.
```

A Gram-based method squares the condition number and tiny singular values may be lost when their squares are calculated. JavaScript deliberately uses a small symmetric Jacobi eigensolver for transparency, not as a replacement for a production direct SVD.

## 4. Optimal low-rank approximation

### 4.1 Truncation

Retain the first k singular modes, where k ranges from zero to q:

```math
\boxed{A_k=U_k\Sigma_kV_k^T
=\sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^T}.
```

Zero rank produces the zero matrix; retaining all q available modes reconstructs A up to floating-point error. If A has exact rank r smaller than q, retaining r positive modes is sufficient.

### 4.2 Hand calculation of rank-one approximation

For the known matrix, keep the first singular term only:

```math
\begin{aligned}
A_1
&=6\left(\frac12\begin{bmatrix}1\\1\\1\\1\end{bmatrix}\right)
\begin{bmatrix}0.6&0.8&0\end{bmatrix}\\
&=\begin{bmatrix}1.8&2.4&0\\1.8&2.4&0\\1.8&2.4&0\\1.8&2.4&0\end{bmatrix}.
\end{aligned}
```

Subtract entry by entry:

```math
A-A_1=
\begin{bmatrix}
-1.2&0.9&0.5\\
1.2&-0.9&0.5\\
-1.2&0.9&-0.5\\
1.2&-0.9&-0.5
\end{bmatrix}.
```

Sum the squared residuals:

```math
\begin{aligned}
\lVert A-A_1\rVert_F^2
&=4(1.2^2+0.9^2+0.5^2)\\
&=4(1.44+0.81+0.25)\\
&=10,
\qquad\lVert A-A_1\rVert_F=\sqrt{10}.
\end{aligned}
```

The omitted singular values are 3 and 1. The same result follows from their squares.

### 4.3 Derivation of the exact error formula

```math
A-A_k=\sum_{i=k+1}^{q}\sigma_i\mathbf{u}_i\mathbf{v}_i^T.
```

The outer products are orthonormal in the Frobenius inner product:

```math
\begin{aligned}
\mathrm{tr}\left((\mathbf{u}_i\mathbf{v}_i^T)^T
                  (\mathbf{u}_j\mathbf{v}_j^T)\right)
&=\mathrm{tr}\left(\mathbf{v}_i(\mathbf{u}_i^T\mathbf{u}_j)\mathbf{v}_j^T\right)\\
&=(\mathbf{u}_i^T\mathbf{u}_j)(\mathbf{v}_j^T\mathbf{v}_i)\\
&=\begin{cases}1,&i=j,\\0,&i\ne j.\end{cases}
\end{aligned}
```

All cross terms vanish on squaring the Frobenius norm. Therefore

```math
\boxed{\lVert A-A_k\rVert_F^2=\sum_{i=k+1}^{q}\sigma_i^2}.
```

In particular,

```math
\lVert A\rVert_F^2=\sum_{i=1}^{q}\sigma_i^2.
```

The spectral norm is the maximum stretch of a unit vector:

```math
\lVert M\rVert_2=\max_{\lVert\mathbf{x}\rVert_2=1}\lVert M\mathbf{x}\rVert_2.
```

For the residual, the greatest omitted stretch is its largest singular value:

```math
\boxed{\lVert A-A_k\rVert_2=\sigma_{k+1}},\qquad k<q.
```

At full rank the theoretical residual is zero.

### 4.4 Why the largest singular values must be kept

The **Eckart–Young–Mirsky theorem** states that the truncated SVD minimizes both Frobenius and spectral reconstruction error among matrices of rank at most k:

```math
\min_{\mathrm{rank}(B)\le k}\lVert A-B\rVert_F
=\sqrt{\sum_{i=k+1}^{q}\sigma_i^2}.
```

```math
\min_{\mathrm{rank}(B)\le k}\lVert A-B\rVert_2=\sigma_{k+1},
\qquad k<q.
```

**Frobenius norm proof.** Let P be the orthogonal projector onto the column space of any candidate B of rank at most k. Since all columns of B lie in that space, PB = B.

Split the residual into orthogonal column-space and complementary-space pieces:

```math
A-B=(I-P)A+(PA-B).
```

Hence

```math
\lVert A-B\rVert_F^2
=\lVert(I-P)A\rVert_F^2+\lVert PA-B\rVert_F^2
\ge\lVert(I-P)A\rVert_F^2.
```

Using singular modes,

```math
\begin{aligned}
\lVert PA\rVert_F^2
&=\sum_{i=1}^{q}\sigma_i^2\lVert P\mathbf{u}_i\rVert_2^2\\
&=\sum_{i=1}^{q}\sigma_i^2\alpha_i,
\qquad\alpha_i=\lVert P\mathbf{u}_i\rVert_2^2.
\end{aligned}
```

The weights lie between zero and one and their sum is at most k: squared projections of orthonormal vectors onto a k-dimensional subspace sum to no more than its dimension. Because singular values are descending, for positive k smaller than q,

```math
\begin{aligned}
\sum_{i=k+1}^{q}\sigma_i^2\alpha_i
&\le\sigma_k^2\sum_{i=k+1}^{q}\alpha_i\\
&\le\sigma_k^2\sum_{i=1}^{k}(1-\alpha_i)\\
&\le\sum_{i=1}^{k}\sigma_i^2(1-\alpha_i).
\end{aligned}
```

Rearranging:

```math
\sum_{i=1}^{q}\sigma_i^2\alpha_i\le\sum_{i=1}^{k}\sigma_i^2.
```

Therefore

```math
\begin{aligned}
\lVert A-B\rVert_F^2
&\ge\lVert A\rVert_F^2-\lVert PA\rVert_F^2\\
&\ge\sum_{i=1}^{q}\sigma_i^2-\sum_{i=1}^{k}\sigma_i^2\\
&=\sum_{i=k+1}^{q}\sigma_i^2.
\end{aligned}
```

Truncated SVD achieves the lower bound, so it is optimal. The zero and full-rank cases follow directly from zero and full reconstruction.

**Spectral norm proof.** Restrict attention to the span of the first k + 1 right singular vectors. A rank-k linear map B cannot be injective on this subspace, so there is a unit vector in it with Bx = 0.

```math
\mathbf{x}=\sum_{i=1}^{k+1}c_i\mathbf{v}_i,
\qquad \sum_{i=1}^{k+1}c_i^2=1.
```

Then

```math
\begin{aligned}
\lVert A-B\rVert_2
&\ge\lVert(A-B)\mathbf{x}\rVert_2\\
&=\lVert A\mathbf{x}\rVert_2\\
&=\sqrt{\sum_{i=1}^{k+1}\sigma_i^2c_i^2}\\
&\ge\sigma_{k+1}.
\end{aligned}
```

Again truncated SVD achieves the bound. If singular values tie at the truncation boundary, an optimal approximation need not be unique.

### 4.5 Retained energy and relative error

For a nonzero matrix, define the retained squared Frobenius energy:

```math
E_k=\frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_{i=1}^{q}\sigma_i^2}.
```

The relative Frobenius error obeys

```math
\frac{\lVert A-A_k\rVert_F}{\lVert A\rVert_F}=\sqrt{1-E_k}.
```

For the known matrix:

```math
E_1=\frac{36}{46}=78.26\%,\qquad E_2=\frac{45}{46}=97.83\%.
```

Retained energy is not the percentage of exactly recovered columns. For a zero matrix the ratio is undefined.

### 4.6 Storage and compression

A dense matrix contains mn scalars. Thin rank-k factors store mk left entries, k singular values, and kn right entries:

```math
\boxed{S_k=k(m+n+1)}.
```

The theoretical compression ratio for positive rank is

```math
R_k=\frac{mn}{k(m+n+1)}.
```

Storage saving requires

```math
k<\frac{mn}{m+n+1}.
```

For this experiment's image:

```math
\begin{aligned}
m&=32,\quad n=40,\quad mn=1280,\\
S_4&=4(32+40+1)=292,\\
R_4&=\frac{1280}{292}\approx4.384.
\end{aligned}
```

The largest integer rank with fewer stored scalars than the dense matrix is 17. The count excludes metadata, container overhead, quantization and entropy coding; it is not a file-size ratio.

Image root mean squared error is computed before visual clipping:

```math
\begin{aligned}
\mathrm{RMSE}(A,A_k)
&=\sqrt{\frac{1}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n}(a_{ij}-(A_k)_{ij})^2}\\
&=\frac{\lVert A-A_k\rVert_F}{\sqrt{mn}}.
\end{aligned}
```

## 5. Principal component analysis

### 5.1 What dimensionality reduction does

Consider N observations, each with d measured features. Rows of X are observations; columns are features.

```math
X\in\mathbb{R}^{N\times d},\qquad
\boldsymbol{\mu}=\frac1N\sum_{i=1}^{N}\mathbf{x}_i.
```

PCA finds orthonormal directions along which centered data has the largest variance. Unlike uncentered SVD, PCA operates on fluctuations relative to the mean.

```math
Z=X-\mathbf{1}\boldsymbol{\mu}^T.
```

The centered columns have zero sample mean:

```math
\mathbf{1}^TZ=\mathbf{0}^T.
```

The covariance matrix is

```math
\boxed{C=\frac{1}{N-1}Z^TZ},\qquad N\ge2.
```

The denominator is the sample covariance convention, distinct from the population convention N. C is symmetric and positive semidefinite.

### 5.2 Derive the principal component using calculus

Project centered observations onto a unit feature direction:

```math
\mathbf{t}=Z\mathbf{v},\qquad \mathbf{v}^T\mathbf{v}=1.
```

The projected mean is zero and the sample variance is

```math
\begin{aligned}
\mathrm{Var}(\mathbf{t})
&=\frac{\mathbf{t}^T\mathbf{t}}{N-1}\\
&=\frac{\mathbf{v}^TZ^TZ\mathbf{v}}{N-1}\\
&=\mathbf{v}^TC\mathbf{v}.
\end{aligned}
```

We maximize that quadratic subject to a unit-length constraint. Without it, simply multiplying the vector by a large scalar could inflate variance.

Introduce a Lagrange multiplier:

```math
\mathcal{L}(\mathbf{v},\lambda)=\mathbf{v}^TC\mathbf{v}
-\lambda(\mathbf{v}^T\mathbf{v}-1).
```

To differentiate component by component, expand the quadratic:

```math
\mathbf{v}^TC\mathbf{v}=\sum_{i=1}^{d}\sum_{j=1}^{d}v_i C_{ij}v_j.
```

Hold every other coordinate fixed when differentiating with respect to the p-th coordinate. Terms involving neither p index vanish; products containing the p-th variable remain. The product rule gives

```math
\begin{aligned}
\frac{\partial}{\partial v_p}(\mathbf{v}^TC\mathbf{v})
&=\sum_{j=1}^{d}C_{pj}v_j+\sum_{i=1}^{d}v_i C_{ip}\\
&=2\sum_{j=1}^{d}C_{pj}v_j,
\end{aligned}
```

where the second equality follows because C is symmetric. Likewise,

```math
\frac{\partial}{\partial v_p}(\mathbf{v}^T\mathbf{v}-1)=2v_p.
```

Stack the coordinate derivatives and set the stationary gradient to zero:

```math
\nabla_{\mathbf{v}}\mathcal{L}=2C\mathbf{v}-2\lambda\mathbf{v}=\mathbf{0}.
```

Therefore

```math
\boxed{C\mathbf{v}=\lambda\mathbf{v}}.
```

Differentiation with respect to lambda enforces the unit norm:

```math
\frac{\partial\mathcal{L}}{\partial\lambda}
=-(\mathbf{v}^T\mathbf{v}-1)=0.
```

Left multiply the eigenvalue equation by the unit eigenvector's transpose:

```math
\mathbf{v}^TC\mathbf{v}=\lambda\mathbf{v}^T\mathbf{v}=\lambda.
```

Why choose the largest eigenvalue? Expand any unit vector in an orthonormal covariance eigenbasis:

```math
\mathbf{v}=\sum_{j=1}^{d}c_j\mathbf{q}_j,\qquad \sum_{j=1}^{d}c_j^2=1.
```

```math
\mathbf{v}^TC\mathbf{v}=\sum_{j=1}^{d}\lambda_jc_j^2
\le\lambda_1\sum_{j=1}^{d}c_j^2=\lambda_1.
```

Equality is achieved by the first eigenvector. Under an additional orthogonality constraint to that direction, the same argument picks the second eigenvector, and so on.

### 5.3 PCA from SVD

Let the thin SVD of the centered matrix be

```math
Z=U\Sigma V^T.
```

Substitute into the covariance formula:

```math
\begin{aligned}
C&=\frac{Z^TZ}{N-1}\\
&=\frac{V\Sigma U^TU\Sigma V^T}{N-1}\\
&=V\frac{\Sigma^2}{N-1}V^T.
\end{aligned}
```

Consequently,

```math
\boxed{\lambda_j=\frac{\sigma_j^2}{N-1}}.
```

Right singular vectors are principal directions. Extra covariance directions beyond thin SVD have zero variance. Sample covariance rank is at most the smaller of N−1 and d because centering removes one independent observation direction.

### 5.4 Projection, scores and reconstruction

Let the first k directions form

```math
V_k=[\mathbf{v}_1\;\mathbf{v}_2\;\cdots\;\mathbf{v}_k]
\in\mathbb{R}^{d\times k}.
```

The reduced representation, called scores:

```math
\boxed{T_k=ZV_k=U_k\Sigma_k\in\mathbb{R}^{N\times k}}.
```

Reconstruct the centered approximation:

```math
\widehat Z=T_kV_k^T=ZV_kV_k^T.
```

Restore the mean:

```math
\boxed{\widehat X=\widehat Z+\mathbf{1}\boldsymbol{\mu}^T}.
```

At rank zero every reconstructed observation equals the training mean. By the truncated SVD theorem, PCA minimizes squared error in the coordinate system used for fitting among rank-k approximations of Z.

The covariance of scores is diagonal:

```math
\begin{aligned}
\frac{T_k^TT_k}{N-1}&=V_k^TCV_k\\
&=\mathrm{diag}(\lambda_1,\ldots,\lambda_k).
\end{aligned}
```

This guarantees uncorrelated scores, not necessarily statistical independence.

### 5.5 Explained variance

For data with nonzero total centered variance,

```math
\mathrm{EVR}_j=\frac{\lambda_j}{\sum_{\ell=1}^{d}\lambda_\ell}
=\frac{\sigma_j^2}{\sum_{\ell=1}^{q}\sigma_\ell^2}.
```

Cumulative explained variance:

```math
\boxed{\mathrm{CEV}_k=\sum_{j=1}^{k}\mathrm{EVR}_j}.
```

A threshold such as 95% is a choice, not a guarantee that discarded directions contain no task-relevant information. For constant data the variance ratio is undefined; the implementation returns zeros as an explicit sentinel.

### 5.6 Worked PCA dataset

Use every combination of a, b, c in {−1, +1}, giving eight rows. Before rotation, centered coordinates are

```math
\mathbf{z}_0=\begin{bmatrix}4a\\2b\\0.5c\end{bmatrix}.
```

Each sign has zero mean, unit squared value and zero cross-product with the other signs averaged over all eight combinations. Rotate the first two axes using the earlier V matrix, then add nonzero feature means:

```math
\mathbf{x}_i=V\mathbf{z}_{0,i}+
\begin{bmatrix}10\\-4\\2\end{bmatrix}.
```

The exact sample covariance is

```math
\begin{aligned}
C&=V\frac{8}{7}\begin{bmatrix}16&0&0\\0&4&0\\0&0&0.25\end{bmatrix}V^T\\
&=\frac87\begin{bmatrix}8.32&5.76&0\\5.76&11.68&0\\0&0&0.25\end{bmatrix}.
\end{aligned}
```

Its eigenvalues are

```math
\lambda_1=\frac{128}{7},\qquad
\lambda_2=\frac{32}{7},\qquad
\lambda_3=\frac{2}{7}.
```

The total variance is 162/7. Divide each component variance by the total:

```math
\mathrm{EVR}_1=\frac{64}{81},\quad
\mathrm{EVR}_2=\frac{16}{81},\quad
\mathrm{EVR}_3=\frac{1}{81}.
```

Thus two components retain

```math
\mathrm{CEV}_2=\frac{80}{81}\approx98.7654\%.
```

Dropping the third component discards a coordinate of magnitude 0.5 from each observation; squared Frobenius error equals eight times 0.25:

```math
\lVert Z-\widehat Z_2\rVert_F=\sqrt{8(0.5)^2}=\sqrt{2}.
```

Across 24 original scalar entries,

```math
\mathrm{RMSE}=\sqrt{\frac{2}{24}}=\frac{1}{\sqrt{12}}\approx0.288675.
```

Both the covariance eigenvalues and all rank errors are verified by Python.

### 5.7 Feature scaling and standardization

When features use incompatible units, a large numerical variance can dominate raw PCA. Standardization changes the coordinate metric rather than merely changing display.

For feature j, the training mean and population standard deviation are

```math
\mu_j=\frac1N\sum_{i=1}^{N}x_{ij},
\qquad
s_j=\sqrt{\frac1N\sum_{i=1}^{N}(x_{ij}-\mu_j)^2}.
```

The standardized matrix is

```math
Z_{ij}=\frac{x_{ij}-\mu_j}{s_j}.
```

If a standard deviation is zero, division is undefined. This implementation explicitly rejects that configuration. Constant features can instead be removed or handled with a documented convention.

The covariance still uses sample denominator N−1. Thus its diagonal for population-standardized features is N/(N−1), not exactly one.

Define the scale matrix:

```math
D=\mathrm{diag}(s_1,\ldots,s_d).
```

Then

```math
Z=(X-\mathbf{1}\boldsymbol{\mu}^T)D^{-1},
\qquad
\widehat X=T_kV_k^TD+\mathbf{1}\boldsymbol{\mu}^T.
```

The standardized reconstruction error is a weighted version of original-unit squared error:

```math
\lVert Z-\widehat Z\rVert_F^2=
\sum_{i=1}^{N}\sum_{j=1}^{d}
\frac{(x_{ij}-\widehat x_{ij})^2}{s_j^2}.
```

This explains why raw PCA may have lower original-unit RMSE than standardized PCA at the same component count. They optimize different objectives.

### 5.8 Data leakage and held-out transformation

Fit mean, scale and component directions only on training observations. For a new observation:

```math
\mathbf{t}_{\mathrm{new}}
=V_k^TD^{-1}(\mathbf{x}_{\mathrm{new}}-\boldsymbol{\mu}_{\mathrm{train}}).
```

Reconstruct:

```math
\widehat{\mathbf{x}}_{\mathrm{new}}
=\boldsymbol{\mu}_{\mathrm{train}}+DV_k\mathbf{t}_{\mathrm{new}}.
```

Do not recompute preprocessing from validation or test data, which would leak information across the split. This experiment applies the existing fit to two held-out rows and checks the full-dimensional inverse. It is a workflow sanity check, not a statistical generalization assessment.

## 6. Experimental design

### 6.1 Controlled matrices

| Case | Shape | Prescribed singular values | Purpose |
| :--- | :--- | :--- | :--- |
| Known | 4 × 3 | 6, 3, 1 | Exact algebra, error and energy |
| Rank deficient | 4 × 3 | 6, 3, 0 | Exact recovery at lower rank |
| Repeated | 4 × 3 | 6, 3, 3 | Nonunique tied singular subspace |
| Synthetic image | 32 × 40 | Measured | Reconstruction versus storage |

For the first three cases, ranks zero through three are recorded. For the image, ranks 0, 1, 2, 4, 8, 16, 24 and 32 are recorded. The feasible comparator preserves the first k columns and zeros remaining columns; it has rank at most k, but is not designed to be optimal.

### 6.2 PCA configurations

The known data uses the balanced rotated example. Scale-sensitive data use the same eight balanced sign combinations:

```math
\mathbf{x}_i=
\begin{bmatrix}20+10a\\3+a+0.5b\\1+0.1c\end{bmatrix},
\qquad a,b,c\in\{-1,+1\}.
```

Centered features have population variances 100, 1.25 and 0.01. The first two correlate because both include a. The third is independent of those signs over this finite design.

| Configuration | Preprocessing | Ranks |
| :--- | :--- | :--- |
| Known raw | Centering | 0, 1, 2, 3 |
| Scale-sensitive raw | Centering | 0, 1, 2, 3 |
| Scale-sensitive standardized | Centering and population standardization | 0, 1, 2, 3 |

The held-out rows are (24, 3.4, 1.07) and (13, 2.3, 0.91). Neither is part of the eight-row fit.

### 6.3 Synthetic image

The original grayscale matrix is deterministic, created without external assets. For zero-based coordinates i and j,

```math
\begin{aligned}
A_{ij}={}&0.45
+0.18\sin\left(\frac{2\pi i}{32}\right)
       \cos\left(\frac{2\pi j}{40}\right)\\
&+0.16\exp\left[-\left(\frac{i-15}{8}\right)^2-\left(\frac{j-19}{10}\right)^2\right]\\
&+0.09\cos\left(\frac{4\pi i}{32}\right)
       \sin\left(\frac{4\pi j}{40}\right)\\
&+0.035\sin(0.13(i+1)(j+1)).
\end{aligned}
```

Smooth terms are separable and hence low-rank; the final texture introduces additional modes. Actual values are in the unit grayscale interval. Reconstructions may leave that interval; only visual display clips to it. Errors use unclipped matrices.

## 7. Results and analysis

Values are rounded for display. CSVs retain full numerical precision.

### 7.1 Controlled SVD

| Rank | Known matrix Frobenius residual | Spectral residual | Energy retained | Feasible comparator residual |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 6.782330 | 6 | 0% | 6.782330 |
| 1 | 3.162278 | 3 | 78.2609% | 5.223026 |
| 2 | 1.000000 | 1 | 97.8261% | 1.000000 |
| 3 | 1.809 × 10⁻¹⁵ | 1.281 × 10⁻¹⁵ | 100% | 0 |

The theoretical full-rank error is zero. Small residuals arise from floating-point computation and are below tolerance. The rank-deficient matrix is recovered at rank two to numerical precision. The repeated-spectrum matrix follows the predicted tails; tied directions are not individually unique.

![Measured residuals and feasible baseline](results/rank_reconstruction.png)

**Figure 1.** The theoretical singular tails (crosses) coincide with measured residuals. The first-column baseline cannot improve on the optimal truncated SVD beyond numerical roundoff.

### 7.2 PCA spectrum and scaling

| Configuration | PC1 share | PC2 share | PC3 share | Cumulative first two |
| :--- | ---: | ---: | ---: | ---: |
| Known raw | 79.0123% | 19.7531% | 1.2346% | 98.7654% |
| Scale-sensitive raw | 99.7457% | 0.2444% | 0.0099% | 99.9901% |
| Scale-sensitive standardized | 63.1476% | 33.3333% | 3.5191% | 96.4809% |

The known raw PCA recovers the theoretically derived fractions. Scale-sensitive raw PCA largely preserves the high-variance first coordinate; standardization spreads variance across directions and makes the third feature a major independent direction. At one component, original-unit RMSE is approximately 0.2930 for raw PCA versus 1.3360 for standardized PCA. The latter deliberately uses different error weights.

![PCA explained variance shares and projected observations](results/pca_variance_and_scores.png)

**Figure 2.** Variance shares change after standardization (left); the known data projects to four repeated positions in the first two components (right). Two observations per position differ in the omitted third coordinate; concentric markers show both signs of PC3 at every position.

At rank two, the standardized model reconstructs held-out original-unit observations:

| Observation | Input | Reconstruction |
| :--- | :--- | :--- |
| 1 | (24, 3.4, 1.07) | (23.788854, 3.423607, 1.07) |
| 2 | (13, 2.3, 0.91) | (13.369505, 2.258688, 0.91) |

The fit is not recomputed for these rows.

### 7.3 Compression measurements

| Rank | Pixel RMSE | Energy retained | Factor scalars | Dense / factors |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.493824 | 0% | 0 | Undefined |
| 1 | 0.102985 | 95.6509% | 73 | 17.5342 |
| 2 | 0.051768 | 98.9010% | 146 | 8.7671 |
| 4 | 0.023323 | 99.7769% | 292 | 4.3836 |
| 8 | 0.020122 | 99.8340% | 584 | 2.1918 |
| 16 | 0.014241 | 99.9168% | 1168 | 1.0959 |
| 24 | 0.007921 | 99.9743% | 1752 | 0.7306 |
| 32 | 7.184 × 10⁻¹⁶ | 100% | 2336 | 0.5479 |

![Original field and rank-limited reconstructions](results/image_reconstructions.png)

**Figure 3.** Each panel uses the same grayscale limits, so contrast differences are not hidden by independent rescaling.

![Reconstruction error versus factor storage](results/compression_tradeoff.png)

**Figure 4.** Errors decrease with increasing rank; high-rank factors eventually occupy more scalar values than the original matrix.

**Interpretation.** Rank four captures the smooth field with RMSE around 0.0233 while storing 292 rather than 1280 scalars. More rank improves reconstruction but consumes storage. The texture is harder to reconstruct than smooth modes. These are not measurements of JPEG/PNG file sizes, inference latency or perceptual quality.

## 8. Verification and reproducibility

### 8.1 Numerical checks

Execution writes 115 comparisons into [verification.csv](results/verification.csv). All passed in the recorded NumPy 2.3.5 run. Each uses absolute error at most

```math
\varepsilon=10^{-9}.
```

Checks cover factor reconstruction, both thin orthogonality conditions, Gram eigenvalues, known spectra, Frobenius energy, exact rank-dependent Frobenius and spectral tails, feasible baseline lower bound, centered means, covariance reconstruction from SVD and eigendecomposition, diagonal score covariance, full inverse transformation and held-out inverse transformation.

The 38 Python tests cover numerical and API contracts: rank-zero and rank-deficient cases, repeated-eigenvalue basis rotation, wide matrices, invalid ranks and nonfinite input, zero energy, zero-variance features, PCA score covariance, preprocessing, holdouts, monotonic image errors and file contracts. See [test_report.txt](results/test_report.txt).

### 8.2 Verification procedure

1. Run the commands from [Quick start](#1-quick-start).
2. Open locally generated run_metadata.json in the evidence directory. Verify 20 matrix rank rows, 12 PCA rank rows, 115 numerical comparisons, 115 passed.
3. Open verification.csv. Every row must have passed=True and absolute error no larger than its tolerance.
4. In matrix_rank_sweep.csv, compare measured and theoretical errors for each rank. Verify known rank one has Frobenius error near 3.162278; rank two has error near 1.
5. In pca_summary.csv, verify known rank two retains approximately 0.987654 of centered variance and original-unit RMSE near 0.288675.
6. Compare generated PNGs with recorded plots; labels, values and broad shapes should agree. Rendering can differ across operating systems.
7. Open docs/index.html and the Experiment 06 lab. Use all three sections, vary ranks from zero through full rank, switch matrix and PCA cases, and reset. Ensure status reports PASS and scientific numbers use powers of ten rather than raw exponential notation.
8. Run combined Python discovery from the root; all six reference experiments together should yield **153 tests**.

### 8.3 Evidence files

| File | Purpose |
| :--- | :--- |
| [matrix_rank_sweep.csv](results/matrix_rank_sweep.csv) | Measured and predicted rank errors, energy, storage |
| [singular_values.csv](results/singular_values.csv) | Ordered singular spectra |
| [pca_summary.csv](results/pca_summary.csv) | Rank-specific variance, transformed residual, original-unit RMSE |
| [pca_components.csv](results/pca_components.csv) | Component variances, variance ratios and loadings |
| [pca_data.csv](results/pca_data.csv) | Input observations |
| [pca_scores.csv](results/pca_scores.csv) | Full component scores |
| [heldout_reconstruction.csv](results/heldout_reconstruction.csv) | Held-out rank-two reconstruction |
| [verification.csv](results/verification.csv) | Numerical assertions |
| [edge_cases.json](results/edge_cases.json) | Edge-case behavior |
| [run_metadata.json](results/run_metadata.json) | Configuration and counts |
| [test_report.txt](results/test_report.txt) | Unit test output |
| [rank_reconstruction.png](results/rank_reconstruction.png) | Rank-error comparisons |
| [pca_variance_and_scores.png](results/pca_variance_and_scores.png) | PCA variance and score projections |
| [image_reconstructions.png](results/image_reconstructions.png) | Image quality by rank |
| [compression_tradeoff.png](results/compression_tradeoff.png) | Error–storage trade-off |

Small floating-point differences and singular-vector sign changes across numerical libraries are expected. Repeated singular values can change the basis inside a tied subspace without changing its projector or optimal residual. Do not compare signed component values bit-for-bit.

## 9. Interactive laboratory

Use the [public laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp06_svd_and_dimensionality_reduction/) once GitHub Pages publishes the main branch, or open [the local HTML](../../docs/exp06_svd_and_dimensionality_reduction/index.html) directly. No network service is required.

- **Low-rank approximation:** choose a known, deficient or repeated matrix; adjust rank; inspect original, reconstruction, residual, spectrum, energy and theoretical error.
- **PCA:** change data/preprocessing; select zero to three components; inspect explained variance, score scatter and transformed versus original-unit errors.
- **Compression:** adjust rank from zero to 32; compare original, reconstruction and amplified residual images; observe storage and the dense break-even line.
- **Reset:** restore default controls.

The browser solver independently performs cyclic Jacobi rotations on a symmetric Gram matrix, constructing a projection from eigenvectors. For a wide input it uses the smaller left Gram matrix. It does not implement production robust SVD or use recorded Python output as the live solver.

The Node test checks 53 browser analytical comparisons, 32 Python rank rows (multiple fields in each row), controls, reset, finite markup, canvas calls and textbook scientific notation. It is a DOM/canvas mock, not a screenshot-based real-browser layout test.

## 10. Repository layout

~~~text
experiments/exp06_svd_and_dimensionality_reduction/
├── README.md
├── __init__.py
├── svd_and_dimensionality_reduction.py
├── visualize.py
├── tests/
│   ├── __init__.py
│   ├── test_svd_and_dimensionality_reduction.py
│   └── browser_logic_test.js
├── research/
│   ├── CODE_WALKTHROUGH.md
│   ├── RESEARCH_LOG.md
│   └── VERIFICATION.md
└── results/
    ├── matrix_rank_sweep.csv
    ├── singular_values.csv
    ├── pca_summary.csv
    ├── pca_components.csv
    ├── pca_data.csv
    ├── pca_scores.csv
    ├── heldout_reconstruction.csv
    ├── verification.csv
    ├── edge_cases.json
    ├── run_metadata.json
    ├── test_report.txt
    ├── rank_reconstruction.png
    ├── pca_variance_and_scores.png
    ├── image_reconstructions.png
    └── compression_tradeoff.png
docs/exp06_svd_and_dimensionality_reduction/index.html
~~~

Additional documentation: [Code walkthrough](research/CODE_WALKTHROUGH.md) · [Research log](research/RESEARCH_LOG.md) · [Verification protocol](research/VERIFICATION.md).

## 11. Limitations and next steps

- This educational first-principles study uses an established numerical library for decomposition. Datasets are tiny and deterministic, not representative of large images or language-model matrices.
- Gram eigendecomposition is a small-scale reference, not the primary method for ill-conditioned SVD.
- PCA maximizes variance, not prediction performance. Low-variance directions can be important.
- The image's qualitative reconstruction and scalar-count compression cannot establish actual file compression or speed.
- PCA is linear; nonlinear phenomena may need nonlinear methods.
- A useful follow-up is a controlled compression study on permitted real datasets or an open-weight model: compare exact and randomized SVD, rank budgets, reconstruction errors, actual serialized bytes, inference latency and downstream quality with holdout evaluation. A new research claim requires literature review, meaningful baselines, uncertainty estimates and independent reproduction.

### Relevance to AI research

SVD and PCA connect directly to low-rank weight approximation, embedding dimensionality analysis, conditioning, spectral monitoring and parameter-efficient adaptation. Low-rank adaptation (LoRA) learns an update factorization rather than simply truncating an existing weight matrix. Replacing a model matrix with a truncated SVD does not guarantee model quality. This study supplies mathematical foundations for testing those claims in later work.
