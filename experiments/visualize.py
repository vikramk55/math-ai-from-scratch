"""Publication-style figures from numerical records (no optimizer logic)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NAVY = "#182c44"
TEAL = "#087f78"
BLUE = "#3566a8"
ORANGE = "#c37a25"
RED = "#b6384c"
PALETTE = {0.01: BLUE, 0.1: TEAL, 0.6: RED}
FLOOR = 1e-15  # plotting floor only, never changes calculated loss


def _style(ax):
    """Consistent readable axes on GitHub light and dark themes."""
    ax.set_facecolor("#ffffff")
    ax.grid(True, alpha=0.2, color="#9babbc")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=NAVY)


def _save(fig, directory: Path, name: str):
    fig.savefig(directory / name, dpi=170, bbox_inches="tight", facecolor="#f8fafc")
    plt.close(fig)


def render_figures(runs, directory, primary_rates, x, y):
    """Render comparisons using actual recorded states, not made-up data."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelcolor": NAVY, "text.color": NAVY,
        "axes.titlecolor": NAVY, "figure.facecolor": "#f8fafc",
        "axes.titleweight": "bold",
    })
    fig, ax = plt.subplots(figsize=(10.3, 5.3), layout="constrained")
    for rate in primary_rates:
        history = runs[rate]
        ax.semilogy(
            [s.epoch for s in history],
            np.maximum([s.loss for s in history], FLOOR),
            linewidth=2.5, color=PALETTE[rate], label=f"η = {rate:g}",
        )
    _style(ax)
    ax.set(title="Same starting point. Very different convergence.",
           xlabel="Gradient updates (epoch 0 is initialization)",
           ylabel="Mean squared error (log scale)")
    ax.legend(frameon=True, loc="best")
    fig.suptitle("EXPERIMENT 01  /  LEARNING-RATE COMPARISON", fontsize=11, color=TEAL, weight="bold")
    _save(fig, directory, "learning_rate_comparison.png")

    history = runs[0.1]
    selected = [history[0], history[min(1, len(history)-1)], history[-1]]
    fig, ax = plt.subplots(figsize=(10.3, 5.4), layout="constrained")
    xx = np.linspace(-2.2, 2.2, 150)
    ax.scatter(x, y, color=NAVY, label="Observed data", s=55, zorder=5)
    ax.plot(xx, 3 * xx + 2, color=TEAL, linewidth=3, label="Data-generating line")
    for state, color, linestyle in zip(selected, [RED, ORANGE, BLUE], ["--", "-", ":"]):
        ax.plot(xx, state.w * xx + state.b, color=color, linestyle=linestyle,
                linewidth=2.1, label=f"Model at epoch {state.epoch}")
    _style(ax)
    ax.set(title="The regression line moves toward the observations",
           xlabel="Input x", ylabel="Output y")
    ax.legend(frameon=True, loc="upper left")
    _save(fig, directory, "prediction_progress.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    w, b = np.meshgrid(np.linspace(-0.4, 3.5, 160), np.linspace(-0.4, 2.4, 150))
    z = 2 * (w - 3)**2 + (b - 2)**2
    contours = left.contour(w, b, z, levels=[0.1, 0.5, 1, 2, 4, 8, 12, 22],
                            cmap="viridis", linewidths=1.3)
    left.clabel(contours, inline=True, fontsize=8)
    path = runs[0.1]
    left.plot([s.w for s in path], [s.b for s in path],
              color=ORANGE, linewidth=2, marker="o", markersize=2.5, label="η = 0.1")
    left.scatter([3], [2], marker="*", color=TEAL, s=125, zorder=6, label="Minimum (3, 2)")
    left.scatter([0], [0], color=RED, s=38, zorder=6, label="Start (0, 0)")
    _style(left)
    left.set(title="Loss contours and parameter path", xlabel="Weight w", ylabel="Bias b")
    left.legend(fontsize=8, loc="lower right")

    eta = np.linspace(0, 0.65, 200)
    right.axvspan(0, 0.5, color=TEAL, alpha=0.12, label="Strictly convergent")
    right.plot(eta, np.abs(1 - 4*eta), linewidth=2.5, color=BLUE, label="|1 − 4η| (weight)")
    right.plot(eta, np.abs(1 - 2*eta), linewidth=2.5, color=ORANGE, label="|1 − 2η| (bias)")
    right.axhline(1, color=RED, linestyle="--", label="Stability boundary")
    right.axvline(0.5, color=RED, linestyle=":", linewidth=2)
    _style(right)
    right.set(title="Why η = 0.5 is the boundary", xlabel="Learning rate η",
              ylabel="Magnitude of error multiplier", xlim=(0, 0.65), ylim=(0, 1.7))
    right.legend(fontsize=8, loc="upper left")
    _save(fig, directory, "stability_analysis.png")
