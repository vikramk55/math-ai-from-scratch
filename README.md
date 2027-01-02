# Mathematical AI from Scratch

A research-oriented collection of first-principles mathematical machine learning experiments. Each study connects mathematical derivation to executable Python, controlled numerical experiments, independent verification, visualizations, and documented limitations.

The project investigates established mathematical foundations as a basis for later research in optimization, deep learning, and language models. It does not claim novel algorithms or generalization from small synthetic experiments.

## Public interactive research laboratories

Explore the completed experiments directly in a browser, without installation, accounts, keys or a backend service.

- [Mathematical AI Research Laboratory](https://vikramk55.github.io/math-ai-from-scratch/)
- [Experiment 01 — Gradient descent and stability](https://vikramk55.github.io/math-ai-from-scratch/exp01_gradient_descent/)
- [Experiment 02 — Multivariable linear regression](https://vikramk55.github.io/math-ai-from-scratch/exp02_multivariable_linear_regression/)
- [Experiment 03 — Logistic regression](https://vikramk55.github.io/math-ai-from-scratch/exp03_logistic_regression/)
- [Experiment 04 — Neural network backpropagation](https://vikramk55.github.io/math-ai-from-scratch/exp04_neural_network_backpropagation/)
- [Experiment 05 — Numerical gradient checking](https://vikramk55.github.io/math-ai-from-scratch/exp05_gradient_checking/)
- [Experiment 06 — SVD and dimensionality reduction](https://vikramk55.github.io/math-ai-from-scratch/exp06_svd_and_dimensionality_reduction/)
- [Experiment 07 — Comparative research report](https://vikramk55.github.io/math-ai-from-scratch/exp07_comparative_research_report/)

The hosted labs run independent JavaScript calculations; Experiment 07 additionally displays a generated recorded-evidence snapshot. Detailed mathematical reports, Python implementation and measured reference results are available in the experiment directories below. New laboratories become available after the corresponding verified changes are merged and GitHub Pages publishes the updated docs.

## Research studies

| Experiment | Mathematical focus | Practical investigation | Status |
| :--- | :--- | :--- | :--- |
| [01 — Gradient descent and stability](experiments/exp01_gradient_descent/README.md) | Partial differentiation, Hessian, eigenvalues | Full-batch gradient descent from scratch; exact convergence boundary, numerical gradient checks | Reference implementation complete |
| [02 — Multivariable linear regression](experiments/exp02_multivariable_linear_regression/README.md) | Matrix algebra, SVD, Hessian conditioning | Least squares, standardization, whitening and spectral stability | Reference implementation complete |
| [03 — Logistic regression](experiments/exp03_logistic_regression/README.md) | Probability, calculus, convexity and likelihood | Stable binary cross-entropy, learning-rate bounds, separation and regularization | Reference implementation complete |
| [04 — Neural network backpropagation](experiments/exp04_neural_network_backpropagation/README.md) | Multivariable chain rule, matrix derivatives | Vectorized forward and backward propagation, XOR, initialization and gradient flow | Reference implementation complete |
| [05 — Gradient checking](experiments/exp05_gradient_checking/README.md) | Numerical differentiation, Taylor series, floating-point error | Finite differences, gradient fault diagnosis, directional checks and local descent validation | Reference implementation complete |
| [06 — SVD and dimensionality reduction](experiments/exp06_svd_and_dimensionality_reduction/README.md) | Eigenvalues, singular value decomposition, covariance | Optimal low-rank approximation, PCA and compression trade-offs | Reference implementation complete |
| [07 — Comparative research report](experiments/exp07_comparative_research_report/README.md) | Spectral geometry, curvature, numerical verification, PCA | Read-only cross-study audit and three new mathematical bridges | Reference implementation complete |
| Next — Transformer mathematics and attention | Vector projections, softmax and scaled dot products | Attention geometry, masks and numerical stability | Planned |
| Later — LLM uncertainty and calibration | Probability and statistical evaluation | Reliability, Brier score and selective prediction | Planned |
| Later — Flagship research study | Hypothesis-driven experimental research | Literature review, matched baselines and downstream evaluation | Planned |

The seven foundational experiments are complete in the reference project. Planned directions are provisional roadmap items, not completed experiments. Each completed study will have its own runnable implementation, mathematical report, tests, reference results and research notes.

## Start with Experiment 01

[**Read the full mathematical report →**](experiments/exp01_gradient_descent/README.md) · [Source code](experiments/exp01_gradient_descent/gradient_descent.py) · [Experiment evidence](experiments/exp01_gradient_descent/results/) · [Code walkthrough](experiments/exp01_gradient_descent/research/CODE_WALKTHROUGH.md)

The study establishes the exact stability boundary for its specified two-parameter quadratic and independently checks all seven learning-rate trajectories. The reference run includes 12 automated tests, 427 numerical states (7 rates × 61 states) and four central-difference gradient checks.

![Measured learning-rate comparison](experiments/exp01_gradient_descent/results/learning_rate_comparison.png)

## Continue with Experiment 02

[**Read the full mathematical report →**](experiments/exp02_multivariable_linear_regression/README.md) · [Source code](experiments/exp02_multivariable_linear_regression/multivariable_linear_regression.py) · [Experiment evidence](experiments/exp02_multivariable_linear_regression/results/) · [Code walkthrough](experiments/exp02_multivariable_linear_regression/research/CODE_WALKTHROUGH.md)

The study investigates feature scaling, correlation and whitening using controlled full-rank least-squares designs and a separate rank-deficient diagnostic. Its reference evidence contains 18 Python tests, eight runs, 968 numerical states, 40 finite-difference checks, and independent solver comparisons.

![Measured conditioning comparison](experiments/exp02_multivariable_linear_regression/results/conditioning_comparison.png)

## Continue with Experiment 03

[**Read the full mathematical report →**](experiments/exp03_logistic_regression/README.md) · [Source code](experiments/exp03_logistic_regression/logistic_regression.py) · [Experiment evidence](experiments/exp03_logistic_regression/results/) · [Code walkthrough](experiments/exp03_logistic_regression/research/CODE_WALKTHROUGH.md)

The study derives the Bernoulli likelihood, sigmoid, binary cross-entropy, gradients and Hessian. It investigates a sufficient global learning-rate bound, complete separation, ridge regularization and classification thresholds. Reference evidence includes 25 Python tests, seven controlled runs, 1,407 states, 24 gradient checks and 72 Hessian checks.

![Measured logistic-regression learning-rate comparison](experiments/exp03_logistic_regression/results/learning_rate_comparison.png)

## Continue with Experiment 04

[**Read the full mathematical report →**](experiments/exp04_neural_network_backpropagation/README.md) · [Source code](experiments/exp04_neural_network_backpropagation/neural_network_backpropagation.py) · [Experiment evidence](experiments/exp04_neural_network_backpropagation/results/) · [Code walkthrough](experiments/exp04_neural_network_backpropagation/research/CODE_WALKTHROUGH.md)

The study derives the multivariable chain rule and matrix gradients for a two-layer sigmoid-output neural network. Seven controlled runs investigate nonlinear XOR capacity, zero initialization, activation saturation, gradient flow and a linear positive control. Reference evidence includes 26 Python tests, 3,507 states, 204 finite-difference gradient checks, and 12 independent scalar forward checks.

![Measured neural-network learning curves](experiments/exp04_neural_network_backpropagation/results/learning_curves.png)

## Continue with Experiment 05

[**Read the full mathematical report →**](experiments/exp05_gradient_checking/README.md) · [Source code](experiments/exp05_gradient_checking/gradient_checking.py) · [Experiment evidence](experiments/exp05_gradient_checking/results/) · [Code walkthrough](experiments/exp05_gradient_checking/research/CODE_WALKTHROUGH.md)

The study derives forward, central and Richardson-extrapolated numerical derivatives and investigates truncation and floating-point error. It audits the actual loss and analytical gradient implementations from Experiments 01–04, comparing coordinate and directional checks, deliberate gradient faults and local Taylor predictions. Reference evidence includes 34 Python tests, 204 scalar sweep rows, 80 model-step rows, 344 coordinate comparisons and 120 directional checks; 10 correct audits pass and 30 injected faults are detected.

![Measured numerical differentiation error sweep](experiments/exp05_gradient_checking/results/scalar_error_sweep.png)

## Continue with Experiment 06

[**Read the full mathematical report →**](experiments/exp06_svd_and_dimensionality_reduction/README.md) · [Source code](experiments/exp06_svd_and_dimensionality_reduction/svd_and_dimensionality_reduction.py) · [Experiment evidence](experiments/exp06_svd_and_dimensionality_reduction/results/) · [Code walkthrough](experiments/exp06_svd_and_dimensionality_reduction/research/CODE_WALKTHROUGH.md)

The study derives the singular value decomposition, optimal low-rank approximation and principal component analysis. Controlled known, deficient and repeated spectra, feature scaling, held-out projection and a synthetic image investigate reconstruction error and factor storage. Reference evidence includes 38 Python tests, 20 matrix rank observations, 12 PCA rank observations and 115 numerical comparisons.

![Measured compression error and factor storage](experiments/exp06_svd_and_dimensionality_reduction/results/compression_tradeoff.png)

## Continue with Experiment 07 — Comparative research report

[**Read the full mathematical report →**](experiments/exp07_comparative_research_report/README.md) · [Source code](experiments/exp07_comparative_research_report/comparative_research_report.py) · [Experiment evidence](experiments/exp07_comparative_research_report/results/) · [Code walkthrough](experiments/exp07_comparative_research_report/research/CODE_WALKTHROUGH.md)

The comparative study consumes 27 source CSV files from the six preceding studies, checks 450 verification groups (83,614 scalar/Boolean comparisons), and carries out three new controlled mathematical bridges: Hessian spectrum versus design SVD and optimization, MSE versus BCE curvature on the same design, and PCA input variance versus target prediction. The engineered low-variance-target example retains approximately 99.9901% input variance with two components but has zero training R². The study includes 36 Python tests, 59 browser bridge comparisons and four figures; it makes no novel-algorithm or real-world generalization claim.

![Input explained variance versus target fit](experiments/exp07_comparative_research_report/results/variance_vs_prediction.png)

## Reproduce the experiments

Clone this repository using the HTTPS URL from its **Code** menu, or download and extract its ZIP. Open a terminal in the repository root (the folder containing this README and `requirements.txt`). Python 3.12 is recommended. No GPU, API key, ML framework or backend server is needed. The dependency versions are pinned in [requirements.txt](requirements.txt).

### Windows (PowerShell)

Create the project-local virtual environment once (reuse it for later experiments):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
.\.venv\Scripts\python.exe -m experiments.exp01_gradient_descent.gradient_descent --output-dir local_runs/exp01_gradient_descent/verification
.\.venv\Scripts\python.exe -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --output-dir local_runs/exp02_multivariable_linear_regression/verification
.\.venv\Scripts\python.exe -m experiments.exp03_logistic_regression.logistic_regression --output-dir local_runs/exp03_logistic_regression/verification
.\.venv\Scripts\python.exe -m experiments.exp04_neural_network_backpropagation.neural_network_backpropagation --output-dir local_runs/exp04_neural_network_backpropagation/verification
.\.venv\Scripts\python.exe -m experiments.exp05_gradient_checking.gradient_checking --output-dir local_runs/exp05_gradient_checking/verification
.\.venv\Scripts\python.exe -m experiments.exp06_svd_and_dimensionality_reduction.svd_and_dimensionality_reduction --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
.\.venv\Scripts\python.exe -m experiments.exp07_comparative_research_report.comparative_research_report --source-root local_runs --source-layout verification --output-dir local_runs/exp07_comparative_research_report/verification
Start-Process .\docs\index.html
```

### macOS / Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest discover -s experiments -t . -v
./.venv/bin/python -m experiments.exp01_gradient_descent.gradient_descent --output-dir local_runs/exp01_gradient_descent/verification
./.venv/bin/python -m experiments.exp02_multivariable_linear_regression.multivariable_linear_regression --output-dir local_runs/exp02_multivariable_linear_regression/verification
./.venv/bin/python -m experiments.exp03_logistic_regression.logistic_regression --output-dir local_runs/exp03_logistic_regression/verification
./.venv/bin/python -m experiments.exp04_neural_network_backpropagation.neural_network_backpropagation --output-dir local_runs/exp04_neural_network_backpropagation/verification
./.venv/bin/python -m experiments.exp05_gradient_checking.gradient_checking --output-dir local_runs/exp05_gradient_checking/verification
./.venv/bin/python -m experiments.exp06_svd_and_dimensionality_reduction.svd_and_dimensionality_reduction --output-dir local_runs/exp06_svd_and_dimensionality_reduction/verification
./.venv/bin/python -m experiments.exp07_comparative_research_report.comparative_research_report --source-root local_runs --source-layout verification --output-dir local_runs/exp07_comparative_research_report/verification
```

Open `docs/index.html` in a browser to launch the research laboratory. Every experiment's reproducibility instructions are maintained in its own README. With all seven reference experiments present, expect `Ran 189 tests` and `OK` from combined discovery. Experiment 01 should report `Analytical trajectory checks and numerical gradient checks: PASS`; Experiment 02 should report `Analytical trajectories, numerical gradients and independent solvers: PASS`. Experiment 03 should report `Numerical derivatives, reference solutions and sufficient descent guarantee: PASS`. Experiment 04 should report `Numerical gradients, scalar forward propagation and constructive XOR reference: PASS`. Experiment 05 should report `Finite differences, gradient fault detection and descent validation: PASS`. Experiment 06 should report `SVD reconstruction, optimal rank errors and PCA covariance checks: PASS`. Experiment 07 should report `Cross-study evidence audit and mathematical bridge checks: PASS` (450/450 groups). The individual experiment reports describe expected results. The generated evidence belongs in `local_runs/`, which is Git-ignored; the recorded reference files remain unchanged. See the verification sections for [Experiment 01](experiments/exp01_gradient_descent/README.md#8-verification-and-reproducibility), [Experiment 02](experiments/exp02_multivariable_linear_regression/README.md#8-verification-and-reproducibility), [Experiment 03](experiments/exp03_logistic_regression/README.md#8-verification-and-reproducibility), [Experiment 04](experiments/exp04_neural_network_backpropagation/README.md#8-verification-and-reproducibility), [Experiment 05](experiments/exp05_gradient_checking/README.md#8-verification-and-reproducibility), [Experiment 06](experiments/exp06_svd_and_dimensionality_reduction/README.md#8-verification-and-reproducibility) and [Experiment 07](experiments/exp07_comparative_research_report/README.md#8-verification-and-reproducibility).

## Running the research laboratory locally

Open [docs/index.html](docs/index.html) from a local copy to view the experiment directory. The [gradient descent lab](docs/exp01_gradient_descent/index.html), [multivariable linear regression lab](docs/exp02_multivariable_linear_regression/index.html), [logistic regression lab](docs/exp03_logistic_regression/index.html), [neural network backpropagation lab](docs/exp04_neural_network_backpropagation/index.html), [numerical gradient checking lab](docs/exp05_gradient_checking/index.html), [SVD and dimensionality reduction lab](docs/exp06_svd_and_dimensionality_reduction/index.html) and [comparative research lab](docs/exp07_comparative_research_report/index.html) run entirely in the browser. When GitHub Pages is enabled and configured to serve `/docs`, the same hub is available at the repository's Pages deployment URL. Use the deployed URL shown by GitHub; viewing HTML source in the repository is not the same as running it.

## Repository layout

```text
math-ai-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
├── .github/workflows/verify.yml
├── experiments/
│   ├── __init__.py
│   ├── exp01_gradient_descent/
│   │   ├── README.md
│   │   ├── gradient_descent.py
│   │   ├── visualize.py
│   │   ├── tests/
│   │   ├── results/
│   │   └── research/
│   ├── exp02_multivariable_linear_regression/
│   │   ├── README.md
│   │   ├── multivariable_linear_regression.py
│   │   ├── visualize.py
│   │   ├── tests/
│   │   ├── results/
│   │   └── research/
│   ├── exp03_logistic_regression/
│   │   ├── README.md
│   │   ├── logistic_regression.py
│   │   ├── visualize.py
│   │   ├── tests/
│   │   ├── results/
│   │   └── research/
│   ├── exp04_neural_network_backpropagation/
│   │   ├── README.md
│   │   ├── neural_network_backpropagation.py
│   │   ├── visualize.py
│   │   ├── tests/
│   │   ├── results/
│   │   └── research/
│   ├── exp05_gradient_checking/
│   │   ├── README.md
│   │   ├── gradient_checking.py
│   │   ├── visualize.py
│   │   ├── tests/
│   │   ├── results/
│   │   └── research/
│   ├── exp06_svd_and_dimensionality_reduction/
│   │   ├── README.md
│   │   ├── svd_and_dimensionality_reduction.py
│   │   ├── visualize.py
│   │   ├── tests/
│   │   ├── results/
│   │   └── research/
│   └── exp07_comparative_research_report/
│       ├── README.md
│       ├── comparative_research_report.py
│       ├── visualize.py
│       ├── tests/
│       ├── results/
│       └── research/
└── docs/
    ├── .nojekyll
    ├── index.html
    ├── exp01_gradient_descent/
    │   └── index.html
    ├── exp02_multivariable_linear_regression/
    │   └── index.html
    ├── exp03_logistic_regression/
    │   └── index.html
    ├── exp04_neural_network_backpropagation/
    │   └── index.html
    ├── exp05_gradient_checking/
    │   └── index.html
    ├── exp06_svd_and_dimensionality_reduction/
    │   └── index.html
    └── exp07_comparative_research_report/
        ├── index.html
        └── dashboard_data.js
```

Future experiment folders are created when their implementations are ready. The root README remains the navigation entry point, not a duplicate of the experiment reports. Optional equation assets, if retained, reside with their experiment.

## Research methodology

Each study records a research question, mathematical assumptions and derivation, predictions made before execution, reproducible code, measured outcomes, verification against an independent reference, failure cases, and limitations. Results are reported with their configuration and numerical tolerances. Independent reproductions and negative findings are encouraged. The original first-principles documentation and implementation were AI-assisted and are intended to be independently verifiable.
