# Experiment 03 — Research log

## Research question

How do probabilistic loss, variable curvature, separation and regularization influence the convergence of binary logistic regression?

## Experimental protocol

Use two deterministic, full-column-rank synthetic designs: 24 overlapping-label observations and four perfectly separable observations. Start at zero. Run seven full-batch gradient descent trials of 200 updates, varying the learning rate and ridge coefficient. Report the training BCE, penalized objective, coefficient norm, gradient norm and threshold-dependent classification metrics. Compare against finite references only where a finite solution exists.

## Predictions from the mathematical design

| Prediction | Observable consequence |
| :--- | :--- |
| Overlap group counts match logits with coefficients ln 2 and ln 3 | Finite exact optimum; numerical gradient near zero |
| Logistic curvature weights are bounded by one-quarter | Computable sufficient global descent interval |
| An aggressive rate is outside this guarantee | Descent may fail; record actual loss increases |
| Separation permits arbitrary confidence along a separating direction | No finite unregularized minimizer; weight norm grows |
| Ridge penalizes large weights | Finite stationary solution on separable data |
| Threshold changes labels, not probabilities | Confusion counts vary while BCE and Brier remain unchanged |

## Recorded observations

- The overlapping unregularized reference objective is approximately 0.519656. At rate 6 the gap first falls below or equals $`10^{-6}`$ at update 5; at rate 1 it first does so at update 34. The rate 0.1 does not achieve this tolerance in 200 updates.
- The aggressive rate 20 (outside the sufficient upper bound 6.857143) increases the initial objective from 0.693147 to 1.044449 and repeatedly increases loss in the reference run. This demonstrates failure of guaranteed descent, not a theorem of divergence to infinity.
- The unregularized separable run reaches weight norm 5.288615 after 200 updates and BCE 0.005036. With ridge 0.1 the norm settles around 1.633506 and training classification accuracy is still 100%.
- With the overlap-safe model fixed, changing threshold from 0.2 to 0.8 reduces recall from about 0.916667 to 0.5 while precision increases from about 0.647059 to 0.857143. BCE and Brier are unchanged.
- The actual records are in [summary.csv](../results/summary.csv), [trajectories.csv](../results/trajectories.csv) and [threshold_sweep.csv](../results/threshold_sweep.csv).

## Verification and failure handling

The first handwritten expectation for the zero-initialization gradient in two tests was incorrect. Grouping the residual sums by feature combination revealed the exact gradient $`(0,-1/6,-1/4)^T`$. Both test expectations and the worked numerical derivation were corrected, rather than changing correct optimizer code.

Initial JavaScript parity checks also attempted to compare every final iterate tightly with Python. The aggressive run's final value differed between the two implementations because accumulated floating-point perturbations were amplified by the unstable update regime. The final parity test checks the six stable configurations tightly and the aggressive configuration by observed loss increases and elevated tail-average objective. The recorded Python evidence is not altered to force agreement.

The stable loss and sigmoid branches avoid overflow for extreme finite logits. The finite-reference path explicitly rejects the dedicated separable unregularized case. Tests check central differences of the gradient and Hessian, exact known solutions, extreme logits, and the separable ridge scalar root.

## Limitations and interpretation

All metrics are computed on tiny deterministic synthetic training sets. No generalization, real-world calibration, wall-clock improvement, or novel optimization method is demonstrated. The safe-rate bound is sufficient, not necessary, and the behavior of a particular outside-bound run is empirical. Numerical values of aggressive trajectories can vary between engines.

## Follow-up

Investigate multi-layer chain-rule computations in Experiment 04. Additional future research might introduce held-out evaluation, noise, class imbalance, probability calibration or comparative optimizer evaluation while controlling for preprocessing and experimental configuration.
