# Experiment 04 — Research log

[← Mathematical report](../README.md) · [Evidence](../results/) · [Verification](VERIFICATION.md)

## Objective

Derive and implement neural network backpropagation, then test both the mathematics and experimental behavior in a controlled setting.

## Hypotheses and measured observations

| Hypothesis | Evidence | Outcome |
| :--- | :--- | :--- |
| The vectorized gradient agrees with numerical differentiation | 204 coordinate checks | Supported within the stated tolerance |
| Vectorized forward computation equals an independent scalar calculation | 12 probes | Supported |
| Nonlinear hidden features can represent XOR | Explicit constructive network; trained tanh and sigmoid runs | Supported |
| Identity hidden activation cannot solve XOR | Affine composition proof; loss approaches ln(2) | Supported |
| Zero initialization stalls balanced XOR with tanh | All gradients zero for 501 states | Supported for this configuration |
| Scaling hidden preactivations reduces initial tanh derivatives | Mean derivative 0.691288 versus 0.032246 | Supported |
| A lower learning rate may require more steps | Fixed tanh at 1 versus 0.05 | Supported for the selected run |

## Design and controls

Same four input points, same fixed initialization for comparable runs, same hidden width and update count; dataset, activation, learning rate or initialization changes according to the run matrix. Fixed parameters were chosen for demonstration; no claim of random-seed robustness is made.

## Findings requiring care

- Lower activation derivatives did not prevent the scaled tanh model from learning. Its starting geometry differs; it reached perfect classification after two updates. The measured gradient reduction is not a universal prediction of training difficulty.
- The zero network has no gradient even though its tanh derivative is one. Balanced residuals and zero weights explain the failure.
- The identity network's effective affine loss is convex, but the factorized network parameters need not have convex loss.
- A perfect four-point training accuracy does not demonstrate generalization; unregularized separable loss may approach zero as weights grow.
- The finite-difference result is local validation at a small number of smooth probes, not a proof for all inputs.

## Reference metrics

- Seven runs; 3,507 states; 28 final predictions.
- Maximum absolute gradient discrepancy: $`1.23819\times10^{-11}`$.
- Maximum scalar forward discrepancy: $`2.22045\times10^{-16}`$.
- Independent constructive XOR reference: all four labels correct.

## Next research questions

Experiment 05 should vary the finite-difference perturbation size, study truncation and rounding errors, and compare numerical gradients with directional checks. Later, robustness studies can use multiple initializations, deeper networks, activation variants and held-out data. These are planned investigations rather than completed claims.
