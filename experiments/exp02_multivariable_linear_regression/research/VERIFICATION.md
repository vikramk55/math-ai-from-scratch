# Experiment 02 — Verification report

## Tested reference configuration

- Python 3.12, NumPy 2.3.5, Matplotlib 3.10.8, Linux.
- Node.js JavaScript checks executed independently.
- Default run: 120 updates, eight runs, 968 states, 40 gradient components.
- An isolated copy of the migrated Experiment 01 repository was used to test integration; the existing user's files and live GitHub repository were not modified.

## Execution results

| Check | Result |
| :--- | :--- |
| Experiment 02 Python unit tests | 18 passed |
| Combined Experiment 01 and 02 Python discovery | 30 passed |
| Experiment 01 JavaScript logic test | Passed |
| Experiment 02 JavaScript logic test | Passed |
| Experiment 01 default numerical reproduction | Passed |
| Experiment 02 default numerical reproduction | Passed |
| Experiment 02 extended run, 500 updates | Passed (4,008 states, 40 gradient checks) |
| Figures | Four generated and visually inspected |
| Markdown math delimiters and relative links | Local static audit |
| Archive integrity | ZIP checked before delivery |

The actual numerical evidence is in [results](../results/); see the [recorded console output](../results/test_report.txt).

## Numerical acceptance criteria

| Metric | Measured maximum, 120 updates | Tolerance |
| :--- | :--- | :--- |
| Component-wise finite-difference error | $`1.55446\times10^{-9}`$ | $`10^{-6}`$ |
| Scale-aware analytical trajectory error | $`5.09819\times10^{-14}`$ | $`2\times10^{-8}`$ |
| Normal-equation original-scale coefficient error | $`1.77636\times10^{-14}`$ | $`10^{-8}`$ |
| SVD original-scale coefficient error | $`1.74794\times10^{-12}`$ | $`10^{-8}`$ |

The use of an infinity-norm scale factor for the trajectory comparison is documented in the report and research log. CSV files retain raw floating-point notation for programmatic inspection.

## Automated checks covered

The 18 Python tests cover dataset construction, correlation, initial loss, scalar gradient values, numerical gradients, Hessian structure, raw and standardized condition numbers, whitening, independent solver recovery, intercept back-transformation after nonzero centering, one-step convergence, closed-form trajectories, stability boundary, rank deficiency, invalid inputs, initialization and generated evidence.

The browser logic test executes the HTML script in Node, independently compares all eight runs with Python reference values, checks expected thresholds, scientific-number formatting, controls and finite SVG coordinates. It is an automated DOM-mock test, not full visual testing.

## Manual checks still required

- Open the local HTML laboratory in a modern browser and try every control. A headless Chromium launch was attempted in the reference environment but the underlying browser executable was missing, so browser layout and full rendering were not independently verified here.
- Preview the committed experiment README on GitHub. The math fences and inline formatting use the same GitHub-native conventions as Experiment 01; exact GitHub rendering was not observed in this environment.
- After merging, verify GitHub Actions and the Pages deployment. The shared workflow was exercised through its equivalent commands, not through a live remote CI job.

Use the [quick start and verification steps](../README.md#8-verification-and-reproducibility) to independently confirm the reference results. Differences in last digits across numerical libraries are expected.
