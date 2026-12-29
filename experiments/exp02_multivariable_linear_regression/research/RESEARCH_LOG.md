# Experiment 02 — Research log

## Study objective

Connect matrix algebra to measurable behavior of a least-squares optimizer. The question is how scale and correlation affect convergence when prediction classes are unchanged.

## Protocol

Eight centered observations per geometry, three features, known intercept and coefficients, noiseless labels, no random seed. For each representation compute the actual Hessian and its extreme eigenvalues, then select the fixed rate minimizing the worst-case spectral contraction. Initialize at zero. Run 120 updates and retain initialization. Separate stability runs vary only the rate in the correlated standardized design.

## Predictions

| Prediction from mathematics | Expected evidence |
| :--- | :--- |
| Orthogonal raw has unequal curvature | Condition number 10,000 |
| Orthogonal standardized gives identity covariance | Condition number 1; one-step convergence at rate 0.5 |
| Correlation survives standardization | Condition number 39 in correlated standardized case |
| Full-rank whitening equalizes curvature | Condition number 1; near-zero loss after one update |
| Boundary multiplier is −1 | Nondecaying error component |
| Above-boundary multiplier is −1.1 | Growing error component |
| Duplicate design column makes rank deficient | Equivalent predictions for different coefficients |

## Recorded observations

All five geometry predictions agree with [geometry.csv](../results/geometry.csv). The raw correlated case had condition number approximately 103,490.64 and final MSE 63.789497 at its best constant rate. Correlated standardized improved to $`2.77039\times10^{-5}`$ after 120 updates. Whitened reached $`1.01073\times10^{-30}`$ and crossed the target at update one.

The correlated standardized run at 90% of the stability limit crossed the target at update 116, even though its worst-case spectral contraction is slightly worse than that of the theoretically optimal constant rate. This is an important distinction between minimax spectral contraction and the actual finite-horizon objective for a specific initialization.

The exact boundary retained MSE about 6.093750; above it the loss reached $`5.23756\times10^{10}`$. The duplicated-column diagnostic returned rank four for five columns, with equal predictions from two different parameter vectors.

## Verification and failure handling

The initial extended-run check used componentwise tolerances for the diverging trajectory. At hundreds of updates, rounding in cancellation-dominated components caused that check to fail even though the vector-scale trajectory agreed. The implementation uses a documented normwise scaled error, retains absolute error, and checks every state. Both the default 120-update run and a separate 500-update run passed the updated check. This does not assert tiny absolute errors for arbitrary divergent states.

The main experiment checks gradients with finite differences and optima with normal equations and an independent SVD reference. Invalid learning rates, constant-feature scaling, rank deficiency and nonfinite iterates have explicit handling. The whitening path rejects numerically singular covariance.

## Interpretation and limits

These results reproduce textbook quadratic optimization properties. They do not constitute algorithmic novelty, evidence on unseen samples or a measured wall-clock acceleration. The study uses a tiny, carefully constructed, full-rank noiseless design except for the dedicated rank-deficient diagnostic.

## Follow-up research

1. Increase correlation and compare condition numbers and threshold crossing over multiple initializations.
2. Add controlled noise, hold out data and evaluate out-of-sample error separately from optimization.
3. Compare regularized covariance whitening, ridge least squares and unscaled methods while accounting for preprocessing cost.
4. Extend the gradient and Hessian analysis to logistic regression, where the Hessian depends on the parameters.

A future claim of novelty requires a literature review, a precisely stated new hypothesis, credible baselines and reproducible evidence. Do not present these foundation studies as novel research.
