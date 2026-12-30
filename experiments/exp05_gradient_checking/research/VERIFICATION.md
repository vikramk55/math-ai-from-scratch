# Experiment 05 — Verification and reproduction checklist

[← Mathematical report](../README.md) · [Code walkthrough](CODE_WALKTHROUGH.md) · [Recorded test report](../results/test_report.txt)

## 1. Environment and commands

Run from the repository root, with all earlier experiments present. Reuse the shared pinned requirements and virtual environment.

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp05_gradient_checking.tests.test_gradient_checking -v
.\.venv\Scripts\python.exe -m experiments.exp05_gradient_checking.gradient_checking --output-dir local_runs/exp05_gradient_checking/verification
.\.venv\Scripts\python.exe -m experiments.exp05_gradient_checking.visualize --evidence-dir local_runs/exp05_gradient_checking/verification --output-dir local_runs/exp05_gradient_checking/verification
node experiments/exp05_gradient_checking/tests/browser_logic_test.js
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
Start-Process .\docs\index.html
~~~

On Linux/macOS substitute `./.venv/bin/python` for the Windows executable and open the HTML with a browser.

## 2. Numerical acceptance criteria

| Test | Criterion |
| :--- | :--- |
| Python tests | 34 for Experiment 05; 115 across reference Experiments 01–05 |
| Scalar study | 204 rows, distinct-point validity flags; forward/central/Richardson order verified at moderate steps |
| Model sensitivity | 80 model-step rows |
| Coordinate audit | 344 comparisons (86 original-gradient coordinates × 4 hypotheses) |
| Correct candidates | 10/10 pass all coordinate checks |
| Injected faults | 30/30 rejected by at least one coordinate |
| Directional comparisons | 120 rows; all 30 correct comparisons pass |
| Mixed tolerance | $`\lvert a_j-n_j\rvert\leq10^{-7}+10^{-5}\max(\lvert a_j\rvert,\lvert n_j\rvert)`$ |
| Descent/ascent | 8 changes; descent negative and ascent positive at each tested step |
| Edge cases | Kink one-sided slopes differ; explicit directional blind spot passes projection and fails coordinate audit |

The reference metadata is [run_metadata.json](../results/run_metadata.json). Last floating-point digits may differ across Python, NumPy/BLAS, JavaScript math libraries and hardware, so compare with tolerances instead of requiring equal file hashes.

## 3. Manual browser checks

- Select exponential in binary64 and vary the nominal step. Observe the three independent derivative estimates and error curves.
- Select binary32 and the smallest step. All methods should report collapsed points; invalid estimates should be absent.
- Reset the scalar study and inspect the best-grid-step summary.
- Select the fixed XOR tanh audit at the default step. All 17 coordinates should pass.
- Switch among the sign, scaling and zero faults. Each should fail on at least one coordinate at the reference step.
- Switch models, probes, and step exponent; check that the tables and discrepancy charts update.
- Check the separate reference summary, ascent/descent results and nondifferentiable/directional examples.
- Confirm mathematical symbols, fractions and superscript scientific notation are readable without console-style exponent strings.
- Inspect the rendered GitHub Markdown and deployed research hub after merging. Five links should work; Experiments 06 and 07 remain planned.

The Node test checks actual JavaScript logic in a DOM mock; actual layout, browser fonts, loading and GitHub's math rendering require separate human verification.

## 4. Evidence and safe reproduction

Review the recorded CSVs rather than relying solely on PASS output. Fine-grained rows include parameter values, candidate and numerical gradients, absolute errors and tolerance ratios. Visualizations are generated from the same CSVs. The explicit output directory avoids changing committed results. The original Experiments 01–04 should remain unchanged.
