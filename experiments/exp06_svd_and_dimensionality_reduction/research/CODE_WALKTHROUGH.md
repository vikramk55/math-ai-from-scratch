# Code walkthrough — Experiment 06

[← Mathematical report](../README.md) · [Implementation](../svd_and_dimensionality_reduction.py) · [Verification](VERIFICATION.md)

## 1. Entry point and data

Run the module from the root. The main function parses the output path, calls run and prints counts only after all checks pass. The output directory is created if needed. No earlier experiment is imported or modified.

- matrix_case creates two orthonormal factor matrices and multiplies them by the input singular values. Three spectra let us test ordinary, deficient and tied cases without knowing a numerical solver's output beforehand.
- pca_data enumerates eight balanced sign combinations. A rotated, translated known covariance dataset demonstrates principal directions; another dataset has strongly different feature variances.
- synthetic_image creates a deterministic grayscale field using NumPy's meshgrid, smooth separable terms and a texture term. No external dataset is loaded.
- as_matrix enforces a finite nonempty two-dimensional array.

## 2. Decomposition and rank truncation

~~~python
u, s, vt = np.linalg.svd(a, full_matrices=False)
approx = (u[:, :k] * s[:k]) @ vt[:k, :]
~~~

With m rows and n columns, q is the smaller dimension. NumPy returns U of shape m × q, s of length q and V-transpose of shape q × n. Multiplying U's first k columns by the first k singular values uses broadcasting: each column is multiplied by the corresponding scalar. Matrix multiplication then sums the rank-one contributions.

```math
A_k=\sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^T.
```

At k = 0 the product of empty inner dimensions gives a zero matrix; at k = q it reconstructs the original input to numerical precision. Invalid rank values cause an explicit exception.

## 3. Rank metrics

The measured error is the Frobenius norm of the residual. Its independent prediction uses only the omitted singular values:

~~~python
error = a - approx
tail = s[k:] @ s[k:]
theoretical_error = np.sqrt(tail)
~~~

```math
\lVert A-A_k\rVert_F=\sqrt{\sum_{i=k+1}^{q}\sigma_i^2}.
```

The default norm of a 2-D NumPy array is Frobenius. Passing ord=2 computes its spectral norm; the theoretical spectral residual is the next singular value or zero at full rank. The retained energy is the sum of retained squared singular values divided by total energy, except for the zero matrix where the fraction is undefined (None). The first-column comparator copies the matrix and zeros columns from k onward, so its rank is necessarily at most k. Factor storage counts k(m+n+1); zero rank has an undefined compression ratio.

## 4. PCA fitting versus transforming

~~~python
mean = x.mean(axis=0)
scale = x.std(axis=0) if standardize else np.ones(x.shape[1])
z = (x - mean) / scale
u, s, vt = thin_svd(z)
variances = s**2 / (len(x)-1)
~~~

Axis zero means compute one quantity for each feature column. Standardization uses population standard deviations (NumPy default ddof=0). A zero scale raises a clear exception. The covariance of the transformed observations uses sample denominator N−1.

```math
C=\frac{Z^TZ}{N-1}=V\frac{\Sigma^2}{N-1}V^T.
```

The right factors are principal directions. fit_pca returns the parameters necessary to apply the same coordinate transformation to future data.

~~~python
scores = ((x - model["mean"]) / model["scale"]) @ model["vt"][:k].T
reconstructed = (scores @ model["vt"][:k]) * model["scale"] + model["mean"]
~~~

Scores have k columns; inverse transformation restores the original number of features. The inverse first projects into centered standardized coordinates, then reverses feature scaling and restores the training mean. Held-out rows use the previously fitted model rather than recomputing means or directions. Transform rejects an empty input matrix; inverse transformation supports a nonempty score matrix with zero columns for rank-zero reconstruction.

## 5. Independent references and numerical contracts

verify_matrix compares factor reconstruction, U and V orthogonality, Gram eigenvalues against squared singular values, and Frobenius energy.

verify_pca independently calls the symmetric covariance eigensolver, compares eigenvalues, reconstructs the covariance with each decomposition, checks score covariance and verifies full-dimensional reconstruction. Signed vector-by-vector comparisons are deliberately avoided: each singular pair may change sign, or a repeated eigenspace may rotate.

```math
\frac{T^T T}{N-1}=\mathrm{diag}(\lambda_1,\ldots,\lambda_q).
```

run records each absolute error with its tolerance. It raises an exception if any numerical assertion fails, so CI cannot mistakenly report success for failed verification. All result data are written via CSV or JSON, using full numerical precision for comparisons.

## 6. Figures

visualize.py reads the generated rank and PCA data from CSV. It draws the controlled residual comparison, PCA variance and scores, and compression curve. The image panel recomputes the deterministic synthetic input and its rank approximations. All panels use a fixed grayscale range. The visualizer makes no changes to source or prior evidence unless the caller explicitly directs output there.

## 7. Browser implementation

The standalone HTML contains its styles, controls and independent JavaScript math. eigenSym starts from a symmetric matrix, copies it, and repeatedly rotates pairs of axes to reduce off-diagonal entries. The accumulating orthogonal matrix contains eigenvectors.

```math
\tau=\frac{a_{qq}-a_{pp}}{2a_{pq}},
\qquad
t=\frac{\mathrm{sign}(\tau)}{\lvert\tau\rvert+\sqrt{1+\tau^2}},
\qquad c=\frac{1}{\sqrt{1+t^2}},\quad s=tc.
```

The code uses positive sign at zero and Math.hypot for numerical stability. Each rotation annihilates the selected off-diagonal element. It stops at a scaled off-diagonal tolerance or raises an error after 100 sweeps. Ordered eigenvectors are used to build the projector for the leading k modes.

```math
A_k=A V_kV_k^T\quad\text{or}\quad A_k=U_kU_k^TA.
```

The smaller left Gram matrix is used for wide inputs, avoiding division by tiny singular values for reconstruction. This educational Gram approach can lose accuracy on ill-conditioned matrices; direct SVD is the Python primary method.

renderMatrix, renderPCA and renderImage read controls and update computed values, tables, charts and canvases. fmt converts small or large values to a mantissa and typeset exponent. init wires controls and displays the numerical verification status. reset restores defaults and recomputes all panes.

The Node test extracts the very same script from index.html; it does not test a duplicate algorithm. Mock DOM/canvas objects exercise event callbacks and rendering logic. CSV comparisons independently check recorded Python results; real browser layout remains a manual check.

## 8. Exercises

- Manually compute the known rank-one approximation, then reproduce it using truncate.
- Change the final singular value from 1 to 0 in a temporary copy. Predict the rank at which residual becomes zero.
- Derive the variance objective with a Lagrange multiplier; predict how scaling one feature changes its covariance.
- Choose the smallest image rank with RMSE below 0.025; compare its storage to dense storage.
- Compare the raw and standardized PCA residuals in their respective coordinate systems. Explain why lower original-unit RMSE does not settle which preprocessing is better for a downstream task.
