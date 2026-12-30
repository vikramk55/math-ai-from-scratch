# Experiment 04 — Verification and reproduction checklist

[← Mathematical report](../README.md) · [Code walkthrough](CODE_WALKTHROUGH.md) · [Recorded test report](../results/test_report.txt)

## 1. Environment and commands

From the repository root, use Python 3.12, the shared requirements, and Node.js 22 or compatible. The following PowerShell commands keep generated results separate from tracked reference data:

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp04_neural_network_backpropagation.tests.test_neural_network_backpropagation -v
.\.venv\Scripts\python.exe -m experiments.exp04_neural_network_backpropagation.neural_network_backpropagation --output-dir local_runs/exp04_neural_network_backpropagation/verification
.\.venv\Scripts\python.exe -m experiments.exp04_neural_network_backpropagation.visualize --evidence-dir local_runs/exp04_neural_network_backpropagation/verification --output-dir local_runs/exp04_neural_network_backpropagation/verification
node experiments/exp04_neural_network_backpropagation/tests/browser_logic_test.js
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
Start-Process .\docs\index.html
~~~

On Linux/macOS use `./.venv/bin/python` in place of the Windows executable path, and open the HTML file with a browser.

## 2. Numerical acceptance criteria

| Test | Criterion |
| :--- | :--- |
| Unit tests | 26 pass for Experiment 04; 81 for reference Experiments 01–04 |
| Trajectory export | 7 × 501 = 3,507 states |
| Finite differences | 204 component errors below $`10^{-7}`$ |
| Scalar forward | 12 maximum errors below $`10^{-12}`$ |
| Constructive XOR | 4 of 4 predictions correct |
| Fixed tanh XOR | 100% training accuracy, loss below 0.003 |
| Fixed sigmoid XOR | 100% training accuracy, loss below 0.02 |
| Identity XOR | Loss approximately ln(2); not 100% accuracy |
| Zero tanh XOR | Exact zero gradients; loss ln(2) |
| Linear identity | 100% accuracy, loss below 0.001 |
| Browser logic | All seven losses within $`10^{-10}`$ of Python, expected accuracies and first perfect epochs |

The reference output is in [run_metadata.json](../results/run_metadata.json). The verification CLI checks the numerical derivatives and scalar forward results, and the constructive reference. Separate tests cover the expected training behavior. Numerical results should be compared with tolerances, not exact file hashes.

## 3. Manual browser checks

- At initialization inspect the first observation's four hidden preactivations and the 17 gradient entries.
- Click **+1 update**. The fixed tanh XOR loss should be about 0.681433.
- Click **Run to 500**. Fixed tanh reaches full training accuracy.
- Change activation to identity; verify the reset and the affine-loss floor.
- Select zero initialization with tanh and XOR; updates must leave the parameters unchanged.
- Check +10, Play/Pause, Reset, invalid learning-rate feedback, prediction table, graph axes and heatmap.
- Confirm small values appear as a mantissa times a superscript power of ten.
- Open the deployed GitHub Pages hub after merging and confirm four links work. Inspect mathematical Markdown on the actual rendered GitHub file.

The browser logic test uses a DOM mock; it cannot validate fonts, clipping or visual rendering. Actual browser and GitHub verification remain separate manual checks.

## 4. Evidence interpretation

The implementation is a first-principles reference, not a trained deployable classifier. CSVs preserve full numerical precision; figures plot the reference data. No performance or novelty claims are inferred from the toy dataset.
