# Mathematical AI from Scratch

A research-oriented collection of first-principles mathematical machine learning experiments. Each study connects mathematical derivation to executable Python, controlled numerical experiments, independent verification, visualizations, and documented limitations.

The project investigates established mathematical foundations as a basis for later research in optimization, deep learning, and language models. It does not claim novel algorithms or generalization from small synthetic experiments.

## Research studies

| Experiment | Mathematical focus | Practical investigation | Status |
| :--- | :--- | :--- | :--- |
| [01 — Gradient descent and stability](experiments/exp01_gradient_descent/README.md) | Partial differentiation, Hessian, eigenvalues | Full-batch gradient descent from scratch; exact convergence boundary, numerical gradient checks | Reference implementation complete |
| 02 — Multivariable linear regression | Matrix algebra | Least squares, feature scaling, conditioning and multivariate optimization | Planned |
| 03 — Logistic regression | Probability and calculus | Likelihood, sigmoid, cross-entropy and classification | Planned |
| 04 — Neural network backpropagation | Chain rule | Vectorized forward and backward propagation | Planned |
| 05 — Gradient checking | Numerical differentiation | Finite differences, error analysis and optimization validation | Planned |
| 06 — SVD and dimensionality reduction | Eigenvalues, singular value decomposition | Low-rank approximation, PCA and compression trade-offs | Planned |
| 07 — Comparative research report | Experimental analysis | Cross-study findings, limitations and follow-up hypotheses | Planned |

Planned studies are roadmap items, not completed experiments. Each completed study will have its own runnable implementation, mathematical report, tests, reference results and research notes.

## Start with Experiment 01

[**Read the full mathematical report →**](experiments/exp01_gradient_descent/README.md) · [Source code](experiments/exp01_gradient_descent/gradient_descent.py) · [Experiment evidence](experiments/exp01_gradient_descent/results/) · [Code walkthrough](experiments/exp01_gradient_descent/research/CODE_WALKTHROUGH.md)

The study establishes the exact stability boundary for its specified two-parameter quadratic and independently checks all seven learning-rate trajectories. The reference run includes 12 automated tests, 427 numerical states (7 rates × 61 states) and four central-difference gradient checks.

![Measured learning-rate comparison](experiments/exp01_gradient_descent/results/learning_rate_comparison.png)

## Reproduce the current experiment

Clone this repository using the HTTPS URL from its **Code** menu, or download and extract its ZIP. Open a terminal in the repository root (the folder containing this README and `requirements.txt`). Python 3.12 is recommended. No GPU, API key, ML framework or backend server is needed. The dependency versions are pinned in [requirements.txt](requirements.txt).

### Windows (PowerShell)

Create the project-local virtual environment once (reuse it for later experiments):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
.\.venv\Scripts\python.exe -m experiments.exp01_gradient_descent.gradient_descent --output-dir local_runs/exp01_gradient_descent/verification
Start-Process .\docs\index.html
```

### macOS / Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest discover -s experiments -t . -v
./.venv/bin/python -m experiments.exp01_gradient_descent.gradient_descent --output-dir local_runs/exp01_gradient_descent/verification
```

Open `docs/index.html` in a browser to launch the research laboratory. Every experiment's reproducibility instructions are maintained in its own README. For Experiment 01, verify `Ran 12 tests`, `OK`, and `Analytical trajectory checks and numerical gradient checks: PASS`. The generated evidence belongs in `local_runs/`, which is Git-ignored; the recorded reference files remain unchanged. The [full experiment report](experiments/exp01_gradient_descent/README.md#8-verification-and-reproducibility) contains the expected results and verification checklist.

## Interactive research laboratory

Open [docs/index.html](docs/index.html) from a local copy to view the experiment directory. The [gradient descent lab](docs/exp01_gradient_descent/index.html) runs entirely in the browser. When GitHub Pages is enabled and configured to serve `/docs`, the same hub is available at the repository's Pages deployment URL. Use the deployed URL shown by GitHub; viewing HTML source in the repository is not the same as running it.

## Repository layout

```text
math-ai-from-scratch/
├── README.md                         # Research index and quick start
├── requirements.txt                  # Shared numerical dependencies
├── .gitignore
├── .github/workflows/verify.yml       # Automated verification
├── experiments/
│   ├── __init__.py
│   └── exp01_gradient_descent/
│       ├── README.md                 # Full report and derivations
│       ├── __init__.py
│       ├── gradient_descent.py
│       ├── visualize.py
│       ├── tests/
│       ├── results/
│       └── research/
└── docs/
    ├── .nojekyll
    ├── index.html                    # Research lab hub
    └── exp01_gradient_descent/
        └── index.html                # Original interactive lab
```

Future experiment folders are created when their implementations are ready. The root README remains the navigation entry point, not a duplicate of the experiment reports. Optional equation assets, if retained, reside with their experiment.

## Research methodology

Each study records a research question, mathematical assumptions and derivation, predictions made before execution, reproducible code, measured outcomes, verification against an independent reference, failure cases, and limitations. Results are reported with their configuration and numerical tolerances. Independent reproductions and negative findings are encouraged. The original first-principles documentation and implementation were AI-assisted and are intended to be independently verifiable.
