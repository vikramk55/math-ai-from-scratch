# Verification record — Experiment 01

## Executed checks

| Check | Observed outcome |
| --- | --- |
| Python environment | Python 3.12.16 / NumPy 2.3.5 / Matplotlib 3.10.8, Linux |
| Default run | Seven learning rates × 61 recorded states; 427 complete records in the trajectory CSV |
| Analytic reference | All states matched recurrence under declared separate weight/loss and bias tolerances |
| Independent central differences | Four points verified; max observed absolute difference about 2.77e-10 |
| Unit tests | 12 tests passed (see results/test_report.txt) |
| Direct script invocation | 20-step trial with a separate output directory passed; reference outputs unchanged |
| Plot review | All three generated PNG figures were opened and visually inspected |
| Optional Node.js check | Pass; exercised controls, numeric state, animation handler, reset, boundary/divergence cases, table length and finite generated SVG coordinates using DOM mock |
| Documentation | Repository-relative links, paired math fences and code fences checked; results verified against CSV and metadata |

## Remaining verification

A real headless Chromium check was attempted but the Chromium executable was not installed in the execution environment. The lab is a self-contained HTML document with no external dependency, and the JavaScript logic check passed; the actual visual layout, native range inputs and animation fidelity in a real browser still need to be tested by opening `docs/exp01_gradient_descent/index.html` locally. This is not a claim that a real browser smoke test passed.

Windows PowerShell steps are provided but were not executed on Windows. GitHub Actions and Pages are configured in source only; deployment and Git authentication have not been performed. No remote repository was created, changed, or published.

## Local acceptance checklist

- Extract ZIP; confirm README, source, tests, docs and results are in one root folder.
- Create a virtual environment and install requirements.
- Run the Python unit tests and default experiment successfully.
- Inspect the regenerated plots and the CSV summary.
- Open docs/exp01_gradient_descent/index.html in Chrome or Edge; adjust w and b, reset and set optimum.
- In the scalar lab choose eta 0.5 and 2 from w=1; check losses 0 and 36.
- In training select eta 0.10, click Next; check w=1.2, b=0.4, loss=9.04. Test +10, Play, Pause, Reset. Select 0.50, verify w cycles 0,6,0. Select 0.60, advance 60 and inspect divergence. Compare seven rows and curves.
- Resize the browser and verify all controls remain accessible.
- Record your own observations in RESEARCH_LOG.md before claiming your own reproduction.
