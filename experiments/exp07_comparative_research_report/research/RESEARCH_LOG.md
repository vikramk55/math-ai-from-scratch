# Research log — Experiment 07

[← Comparative report](../README.md) · [Verification](VERIFICATION.md)

## Objective

Consolidate six completed mathematical experiments into a reproducible comparative study, without combining incomparable objectives into a universal ranking. Read their recorded numerical evidence, verify provenance and consistency, and investigate direct cross-study mathematical relationships.

## Design and predictions

| Bridge | Controlled variables | Changed variable | Expected result |
| :--- | :--- | :--- | :--- |
| Spectral | Same target and initialization within geometry; 120 updates | Raw, standardized, whitened coordinates | Hessian/SVD identity; curvature-dependent contraction |
| Curvature | Same 24-row design, no ridge | Objective and logistic parameter scale | Factor eight at zero; bounded BCE curvature |
| Prediction | Same 8-row orthogonal design and retained rank | Original target versus constructed low-variance target | High explained variance can coexist with zero fitted R² |

The predictions follow known mathematical identities. The work does not claim new mathematical theory. The additional observations are computed by executable code, not transcribed from earlier prose.

## Measured results

- 27 source CSV files were read and fingerprinted.
- 450/450 audit groups passed; 83,614 scalar/Boolean comparisons.
- The five spectral observations match the predicted Hessian spectrum, minimax multiplier and worst-case loss bound. Correlated condition numbers: raw approximately 103,491; standardized 39; whitened approximately 1.
- On the identical overlap design, the largest MSE eigenvalue is 2.333333, versus 0.291667 for BCE at zero. BCE maximum curvature declines to approximately 0.013963 at the tested scale ten while remaining within its sufficient global bound.
- Two input components explained 99.9901% of the raw orthogonal feature variance. The original target retained approximately 99.6337% training R², but the intentionally low-variance target retained approximately zero. At three components both training fits were exact up to roundoff.
- 36 experiment tests passed, as did the 189-test combined suite. Seven JavaScript logic suites passed, including the new dashboard's 59 independent numerical comparisons.
- All six source runners were executed in a fresh output hierarchy. The same audit passed on those regenerated data.

## Diagnostic incident and resolution

During development the neural-network identity XOR replay initially reported a mismatch in accuracy. Its earlier implementation deliberately resolves near-zero logit ties with a threshold of −10⁻¹². The first replay used a naive sigmoid threshold of 0.5, which disagreed near roundoff ties. The replay was corrected to use the explicit original prediction convention, not by loosening the numeric tolerance or modifying the source files. The complete audit subsequently passed. This demonstrates why evaluation definitions must be preserved when comparing results.

A plotting syntax error in the first figure-generator draft was also corrected before delivery. All four final reference figures were generated successfully.

A Windows integration test subsequently reported a mismatch for the intentionally aggressive Experiment 03 trajectory (learning rate 20). The full long-horizon replay was too strict for a run outside the sufficient descent bound. A controlled local perturbation demonstrated amplification of roundoff-scale differences; the precise Windows arithmetic difference was not directly measured. The correction verifies zero initialization and each gradient update at or above that bound, using the unchanged numeric tolerance. Regression checks accept a roundoff-perturbed valid trajectory and reject a wrong initial state or incorrect transition. All earlier evidence remains untouched. The number of audit groups, scalar comparisons and unit tests is unchanged.

## Negative findings and practical implications

- A mathematically stable learning rate can have slow worst-case contraction.
- Standardization alone does not remove correlation.
- A fixed learning rate that works for one loss scale need not transfer to another objective.
- Correct gradients do not overcome insufficient model capacity, zero initialization, or generalization problems.
- Input variance retention is not evidence of predictive benefit. Compression must be measured against task relevance.
- Numerical verification counts do not constitute statistical sample sizes.

## Limitations

Fixed synthetic datasets and small controlled dimensions limit external validity. The experiments use training metrics and deliberate faults, not representative independent random samples. The new comparisons are reproducible demonstrations of established results, not a new algorithm, a real-world benchmark, or an employment credential.

## Next hypothesis

For a future flagship research study, first review prior work and choose one measurable gap. A feasible direction is to test how a fixed low-rank budget changes downstream utility when selected by input variance versus a task-aware baseline. Use a permitted real dataset or model, a train-only fit, matched evaluation conditions, independent seeds where relevant, actual storage/latency measurements and uncertainty estimates. This remains planned.
