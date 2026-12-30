# Experiment 05 — Research log

[← Mathematical report](../README.md) · [Evidence](../results/) · [Verification](VERIFICATION.md)

## Objective

Distinguish numerical approximation from analytical differentiation, quantify the limitations imposed by finite precision, and create a reusable diagnostic harness for the mathematical implementations developed in Experiments 01–04.

## Hypotheses and observations

| Hypothesis | Measured evidence | Outcome |
| :--- | :--- | :--- |
| Forward, central and Richardson errors exhibit the expected local orders | Exponential, binary64, decade step comparison | Supported in the truncation-dominated region |
| The centered derivative of a quadratic has no truncation error in exact arithmetic | Symbolic derivation and scalar sweep | Supported; floating-point error remains |
| Smaller nominal perturbations are not always better | Exponential scalar error curves | Supported |
| Binary32 loses distinct perturbations earlier than binary64 | Explicit validity flags in 204 rows | Supported |
| All earlier implemented gradients agree with independent numerical loss differences at selected probes | 10 correct audits, 86 original-gradient components | Supported |
| Synthetic sign, scale and suppressed-coordinate bugs are detectable | 30 deliberately faulty audits | All rejected |
| Cheaper directional tests can miss faults | Explicit orthogonal error construction | Supported |
| Local negative-gradient direction decreases the XOR network loss | Four measured descent and four ascent steps | Supported at this probe |
| Central difference at an absolute-value kink can be misleading | One-sided estimates +1 and −1; centered estimate 0 | Supported |

## Design decisions

- Retain both the binary32 and binary64 scalar experiments. Explicitly encode the point and step so the analytical comparator matches the encoded point.
- Use the actual prior-study loss and gradient functions in Python, including the Experiment 03 ridge penalty. Preserve earlier source files.
- Use fixed non-stationary probes and a declared audit step of $`10^{-5}`$ with mixed tolerances, not a post-hoc optimized threshold for every probe.
- Reuse coordinate numerical references across candidate faults. The faults deliberately target an observable coordinate or scale the vector; detection counts do not imply broad real-world bug coverage.
- Use absolute difference and a dimensionless tolerance ratio; report worst coordinates by ratio separately from worst absolute error.
- Distinguish rejected collapsed perturbations from valid estimates with high numerical error.
- Measure direction-based loss changes without actually continuing training.

## Key reference measurements

- 204 scalar rows, including 56 invalid perturbation rows.
- 80 model-step sweep rows.
- 344 coordinate comparisons across 86 original-gradient coordinates and four hypotheses.
- Correct audit maximum absolute discrepancy: $`1.07397\times10^{-9}`$.
- Correct audit maximum tolerance ratio: $`1.90421\times10^{-4}`$.
- 10/10 correct audits passed; 30/30 faulty audits rejected.
- 30 correct directional comparisons passed and 90 injected-fault directional comparisons were rejected in this design.
- In the separate directional blind spot, the wrong gradient passes the chosen projection but fails coordinate checking.

## Limitations

Results apply to selected smooth objectives, parameter states, finite-difference steps and tolerances. A shared conceptual error in both loss and gradient might still pass. The fixed tests do not prove general correctness or characterize large-scale runtime. Last digits of floating-point results may differ by platform.

## Next research questions

Experiment 06 will investigate SVD, eigenvalues, low-rank approximation and dimensionality reduction. A possible later extension of gradient checking is scale-aware step selection, randomized normalized directions, higher-precision reference computations and numerical testing of deeper architectures. These extensions are proposed, not claimed as completed results.
