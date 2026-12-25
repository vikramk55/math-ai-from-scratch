"""Experiment 01: full-batch gradient descent on a fixed synthetic dataset.

Run from the repository root: python -m experiments.exp01_gradient_descent.gradient_descent
No optimizer, regression estimator, automatic differentiation, or ML training
library is used. NumPy supplies array arithmetic; Matplotlib supplies plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Fixed, noiseless observations drawn from y = 3x + 2.
X = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
Y = np.array([-4, -1, 2, 5, 8], dtype=np.float64)
PRIMARY_RATES = (0.01, 0.1, 0.6)
BOUNDARY_RATES = (0.25, 0.49, 0.5, 0.51)
DEFAULT_EPOCHS = 60
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Step:
    """State BEFORE the next update, or final state at the last epoch."""

    epoch: int
    w: float
    b: float
    loss: float
    dw: float
    db: float


def loss_function(w: float, b: float) -> float:
    """L(w,b) = (1/n) * sum((w*x_i + b - y_i)**2)."""
    predictions = w * X + b
    errors = predictions - Y
    return float(np.mean(errors**2))


def calculate_gradients(w: float, b: float) -> tuple[float, float]:
    """Analytic batch partial derivatives obtained by the chain rule."""
    predictions = w * X + b
    errors = predictions - Y
    dw = 2 * np.mean(X * errors)
    db = 2 * np.mean(errors)
    return float(dw), float(db)


def gradient_descent(learning_rate: float, epochs: int = DEFAULT_EPOCHS) -> list[Step]:
    """Start at (0, 0); record epoch zero and each simultaneous update."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
        raise ValueError("epochs must be a nonnegative integer")

    w, b = 0.0, 0.0
    history: list[Step] = []
    for epoch in range(epochs + 1):
        loss = loss_function(w, b)
        dw, db = calculate_gradients(w, b)
        if not all(math.isfinite(v) for v in (w, b, loss, dw, db)):
            raise FloatingPointError(f"Non-finite state at epoch {epoch}")
        history.append(Step(epoch, w, b, loss, dw, db))
        if epoch < epochs:
            # Both gradients were evaluated at the SAME old parameters.
            w, b = w - learning_rate * dw, b - learning_rate * db
    return history


def closed_form(learning_rate: float, epoch: int) -> tuple[float, float, float]:
    """Independent recurrence solution for this dataset and zero initialization."""
    w = 3.0 * (1.0 - (1.0 - 4.0 * learning_rate) ** epoch)
    b = 2.0 * (1.0 - (1.0 - 2.0 * learning_rate) ** epoch)
    loss = 18.0 * (1.0 - 4.0 * learning_rate) ** (2 * epoch)
    loss += 4.0 * (1.0 - 2.0 * learning_rate) ** (2 * epoch)
    return w, b, loss


def numerical_gradients(w: float, b: float, h: float = 1e-5) -> tuple[float, float]:
    """Central finite differences; independent check of the analytic derivatives."""
    if not math.isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive")
    dw = (loss_function(w + h, b) - loss_function(w - h, b)) / (2 * h)
    db = (loss_function(w, b + h) - loss_function(w, b - h)) / (2 * h)
    return dw, db


def hessian() -> np.ndarray:
    """H = 2 A.T A / n; A contains x and a column of ones."""
    design = np.column_stack((X, np.ones_like(X)))
    return 2.0 * design.T @ design / len(X)


def convergence_limit() -> float:
    """For this positive-definite quadratic, 0 < eta < 2/lambda_max."""
    largest = float(np.linalg.eigvalsh(hessian())[-1])
    return 2.0 / largest


def theory_regime(rate: float) -> str:
    """Asymptotic regime; exact equality is intentional for these fixed rates."""
    bound = convergence_limit()
    if rate < bound:
        return "convergent"
    if rate == bound:
        return "boundary (non-convergent)"
    return "divergent"


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write reproducible tabular evidence; no system-specific paths in outputs."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(output_dir: Path, epochs: int = DEFAULT_EPOCHS) -> None:
    """Run primary and boundary trials, verify theory, and export evidence."""
    # Import here so numerical tests do not initialize a plotting backend.
    import matplotlib

    matplotlib.use("Agg")
    if __package__:
        from .visualize import render_figures
    else:
        from visualize import render_figures

    output_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    trajectories = []
    summaries = []
    for rate in sorted(set(PRIMARY_RATES + BOUNDARY_RATES)):
        history = gradient_descent(rate, epochs)
        runs[rate] = history
        discrepancies = []
        for state in history:
            expected = closed_form(rate, state.epoch)
            actual = np.array([state.w, state.b, state.loss])
            reference = np.array(expected)
            # A huge divergent weight can cause cancellation in the bias gradient.
            # Use a separate absolute bias tolerance for the default 60-step study.
            weight_loss_match = np.allclose(actual[[0, 2]], reference[[0, 2]], rtol=1e-9, atol=1e-10)
            bias_match = math.isclose(actual[1], reference[1], rel_tol=1e-9, abs_tol=1e-6)
            if not (weight_loss_match and bias_match):
                raise AssertionError(f"Theory mismatch at eta={rate}, epoch={state.epoch}")
            discrepancies.append(float(np.max(np.abs(actual - reference) / np.maximum(1, np.abs(reference)))))
            trajectories.append({"learning_rate": rate, **asdict(state)})
        final = history[-1]
        summaries.append({
            "learning_rate": rate,
            "experiment": "primary" if rate in PRIMARY_RATES else "boundary",
            "epochs": epochs,
            "theory_regime": theory_regime(rate),
            "final_weight": final.w,
            "final_bias": final.b,
            "initial_loss": history[0].loss,
            "final_loss": final.loss,
            "max_scaled_theory_discrepancy": max(discrepancies),
        })

    check_points = [(0.0, 0.0), (0.7, -0.3), (1.2, 0.4), (3.0, 2.0)]
    checks = []
    for w, b in check_points:
        analytic = np.array(calculate_gradients(w, b))
        numeric = np.array(numerical_gradients(w, b))
        if not np.allclose(analytic, numeric, atol=1e-7, rtol=1e-7):
            raise AssertionError(f"Gradient check failed at ({w}, {b})")
        checks.append({
            "w": w, "b": b,
            "analytic_dw": float(analytic[0]), "analytic_db": float(analytic[1]),
            "numerical_dw": float(numeric[0]), "numerical_db": float(numeric[1]),
            "max_absolute_error": float(np.max(np.abs(analytic - numeric))),
        })

    write_csv(output_dir / "trajectories.csv", trajectories)
    write_csv(output_dir / "summary.csv", summaries)
    write_csv(output_dir / "gradient_checks.csv", checks)
    metadata = {
        "dataset": {"x": X.tolist(), "y": Y.tolist()},
        "initialization": {"w": 0.0, "b": 0.0},
        "epochs": epochs,
        "primary_rates": list(PRIMARY_RATES),
        "boundary_rates": list(BOUNDARY_RATES),
        "hessian": hessian().tolist(),
        "strict_upper_learning_rate": convergence_limit(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "system": platform.system(),
        },
        "verification": "All trajectory states matched the analytical solution within tolerance; all central-difference checks passed.",
        "tolerances": {"weight_loss_rtol": 1e-9, "weight_loss_atol": 1e-10, "bias_atol": 1e-6, "bias_rtol": 1e-9, "gradient_atol": 1e-7, "gradient_rtol": 1e-7},
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    render_figures(runs, output_dir, PRIMARY_RATES, X, Y)

    print(f"Gradient descent | {epochs} updates | initial loss = 22")
    print(f"Convergence requires 0 < eta < {convergence_limit():.2f}")
    print(f"{'eta':>6} {'w':>15} {'b':>12} {'final loss':>17}  regime")
    for row in summaries:
        print(f"{row['learning_rate']:6.2f} {row['final_weight']:15.6g} "
              f"{row['final_bias']:12.6g} {row['final_loss']:17.9e}  {row['theory_regime']}")
    print("Analytical trajectory checks and numerical gradient checks: PASS")
    print(f"Evidence written to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run_experiment(args.output_dir, args.epochs)


if __name__ == "__main__":
    main()
