# Research log — Experiment 06

[← Mathematical report](../README.md) · [Verification](VERIFICATION.md)

## Scope and questions

This controlled study connects SVD, PCA, and reconstruction error to the spectral and conditioning concepts from Experiments 01–02. It is a verification of established mathematics, not an original algorithm claim.

## Design

- Construct orthonormal factors with spectra (6, 3, 1), (6, 3, 0) and (6, 3, 3). The exact spectra are known before decomposition.
- Sweep every rank of the small matrices. Compare each measured residual with the exact theoretical tail and the first-column comparator.
- Construct two eight-observation datasets with known geometry. Compare centered and population-standardized PCA; hold out two additional observations for transform/inverse-transform sanity checks.
- Create a bounded 32 × 40 synthetic field with low-rank smooth modes and fine texture. Compare eight retained ranks and the cost of factor storage.
- Compare NumPy's direct SVD with independent Gram/covariance eigenvalue references, and separately implement a browser Jacobi eigensolver.

## Recorded observations

| Observation | Finding |
| :--- | :--- |
| Known matrix | Rank-one Frobenius error = 3.162278; rank-two = 1 |
| Rank deficiency | Rank two recovers the input to floating-point precision |
| Repeated modes | Direction signs and orientation within a tied subspace are nonunique |
| Known PCA | Two components retain 98.7654% of centered variance |
| Scale-sensitive raw PCA | First component retains 99.7457% |
| Standardized PCA | First component retains 63.1476%; first two retain 96.4809% |
| Rank-four image | RMSE = 0.023323; factor count = 292 versus dense 1280 |
| Rank-24 image | Improved error but 1752 scalar factors, exceeding dense storage |

All 115 numerical checks passed; 38 Python tests passed. The browser logic test compares all 32 matrix and PCA rank rows against Python evidence. See recorded [metadata](../results/run_metadata.json), [assertions](../results/verification.csv), and [test report](../results/test_report.txt).

## Negative findings and caveats

- Full-rank factors can occupy more storage than dense matrices.
- Standardized PCA does not minimize raw-unit error. A lower raw PCA error does not demonstrate that it would work better on a downstream standardized prediction task.
- Gram-based eigenvalue decomposition is less stable near rank deficiency than direct SVD; we avoid claiming accurate recovery of arbitrarily small singular values.
- Repeated singular values imply nonunique optimal subspaces when a tie crosses the rank boundary.
- The held-out observations illustrate preprocessing discipline; two examples cannot establish generalization.
- The synthetic image is deliberately structured; real-world images and model parameters can have different spectra.
- Scientific notation is formatted for human reading in README and lab; raw CSV numbers are kept for computations.

## Next question

For the comparative report, identify how spectral quantities explain the conditioning and stability observations across earlier experiments. A subsequent research extension could evaluate low-rank approximation of a permitted real model layer under a fixed storage or compute budget, using measured downstream quality, latency, and storage with honest baselines.
