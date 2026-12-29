"""Reproducible least-squares and conditioning experiment using NumPy only."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRUE_THETA = np.array([1.5, 2., -0.8, 5.])
TOLERANCE = 1e-6


def dataset(geometry: str) -> tuple[np.ndarray, np.ndarray]:
    """Eight centered observations with exact linear targets."""
    rho = {"orthogonal": 0., "correlated": .95}[geometry]
    u = np.repeat([-1., 1.], 4)
    v = np.tile(np.repeat([-1., 1.], 2), 2)
    z = np.tile([-1., 1.], 4)
    x = np.column_stack((u, 10*v, .1*(rho*u + np.sqrt(1-rho**2)*z)))
    return x, design_matrix(x) @ TRUE_THETA


def design_matrix(x: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(x)), x))


@dataclass(frozen=True)
class Transform:
    mean: np.ndarray
    scale: np.ndarray
    whitening: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale) @ self.whitening

    def raw_parameters(self, theta: np.ndarray) -> np.ndarray:
        beta = (self.whitening @ theta[1:]) / self.scale
        return np.r_[theta[0] - self.mean @ beta, beta]


def fit_transform(x: np.ndarray, representation: str) -> Transform:
    p = x.shape[1]
    if representation == "raw":
        return Transform(np.zeros(p), np.ones(p), np.eye(p))
    if representation not in {"standardized", "whitened"}:
        raise ValueError("Unknown representation")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("Cannot scale constant features")
    w = np.eye(p)
    if representation == "whitened":
        z = (x - mean) / scale
        eig, q = np.linalg.eigh(z.T @ z / len(z))
        if eig.min() <= 1e-12:
            raise ValueError("Whitening requires full-rank covariance")
        w = (q * (1/np.sqrt(eig))) @ q.T
    return Transform(mean, scale, w)


def loss(a: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    r = a @ theta - y
    return float(r @ r / len(y))


def gradient(a: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return 2 * (a.T @ (a @ theta - y)) / len(y)


def hessian(a: np.ndarray) -> np.ndarray:
    return 2 * a.T @ a / len(a)


def finite_difference(a, y, theta, eps=1e-5):
    g = np.empty_like(theta, dtype=float)
    for j in range(len(theta)):
        d = np.zeros_like(theta, dtype=float)
        d[j] = eps
        g[j] = (loss(a, y, theta+d) - loss(a, y, theta-d)) / (2*eps)
    return g


def normal_solution(a, y):
    if np.linalg.matrix_rank(a) != a.shape[1]:
        raise ValueError("Normal-equation solution is not unique")
    return np.linalg.solve(a.T @ a, a.T @ y)


def svd_solution(a, y):
    return np.linalg.lstsq(a, y, rcond=None)[0]


def descent(a, y, eta, epochs, theta0=None):
    """Return all states, including initialization (step 0)."""
    if epochs < 0 or not np.isfinite(eta) or eta <= 0:
        raise ValueError("Use a positive finite rate and nonnegative updates")
    theta = np.zeros(a.shape[1]) if theta0 is None else np.array(theta0, dtype=float)
    states = [theta.copy()]
    for _ in range(epochs):
        theta = theta - eta * gradient(a, y, theta)
        if not np.all(np.isfinite(theta)):
            raise FloatingPointError("Nonfinite iterate; reduce learning rate or updates")
        states.append(theta.copy())
    return np.asarray(states)


def analytical_trajectory(a, y, eta, epochs, theta0=None):
    theta0 = np.zeros(a.shape[1]) if theta0 is None else np.asarray(theta0)
    star = svd_solution(a, y)
    eig, q = np.linalg.eigh(hessian(a))
    modes = q.T @ (theta0 - star)
    return star + (((1-eta*eig)**np.arange(epochs+1)[:, None]) * modes) @ q.T


def curvature(a):
    eig = np.linalg.eigvalsh(hessian(a))
    if eig[0] <= 0:
        raise ValueError("Positive-definite Hessian required")
    return eig, float(eig[-1]/eig[0]), float(2/eig[-1]), float(2/(eig[0]+eig[-1]))


CASES = [
    ("orthogonal", "raw"), ("orthogonal", "standardized"),
    ("correlated", "raw"), ("correlated", "standardized"),
    ("correlated", "whitened"),
]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rank_diagnostic():
    x, y = dataset("orthogonal")
    a = design_matrix(np.column_stack((x, x[:, 0])))
    theta = svd_solution(a, y)
    null_vector = np.array([0., 1., 0., 0., -1.])
    return {
        "columns": a.shape[1], "rank": int(np.linalg.matrix_rank(a)),
        "minimum_norm_parameters": theta.tolist(),
        "minimum_norm_loss": loss(a, y, theta),
        "alternative_parameters": (theta + 3*null_vector).tolist(),
        "alternative_loss": loss(a, y, theta + 3*null_vector),
        "null_vector_norm_after_design": float(np.linalg.norm(a @ null_vector)),
    }


def run(output_dir: Path, epochs: int = 120):
    if not 1 <= epochs <= 500:
        raise ValueError("Experiment supports 1 to 500 updates")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, trajectory, checks, geometries, solvers = [], [], [], [], []
    for geo, rep in CASES:
        x, y = dataset(geo)
        transform = fit_transform(x, rep)
        a = design_matrix(transform.apply(x))
        eig, kappa, bound, opt = curvature(a)
        normal, svd = normal_solution(a, y), svd_solution(a, y)
        normal_raw, svd_raw = transform.raw_parameters(normal), transform.raw_parameters(svd)
        solvers.append(dict(geometry=geo, representation=rep, normal_loss=loss(a,y,normal),
                            svd_loss=loss(a,y,svd), max_prediction_difference=float(np.max(np.abs(a@(normal-svd)))),
                            max_normal_parameter_error=float(np.max(np.abs(normal_raw-TRUE_THETA))),
                            max_svd_parameter_error=float(np.max(np.abs(svd_raw-TRUE_THETA)))))
        geometries.append(dict(geometry=geo, representation=rep,
                               **{f"lambda_{j+1}": float(e) for j,e in enumerate(eig)},
                               condition_number=kappa, eta_bound=bound, eta_optimal=opt))
        for point, theta in [("initial", np.zeros(4)), ("probe", np.array([.3,-.7,.2,1.1]))]:
            g, fd = gradient(a,y,theta), finite_difference(a,y,theta)
            for j in range(4):
                checks.append(dict(geometry=geo, representation=rep, point=point, parameter=j,
                                   analytical=float(g[j]), numerical=float(fd[j]), absolute_error=float(abs(g[j]-fd[j]))))
        rates = [("optimal", opt)]
        if (geo, rep) == ("correlated", "standardized"):
            rates += [("below_bound", .9*bound), ("boundary", bound), ("above_bound", 1.05*bound)]
        for name, eta in rates:
            states = descent(a,y,eta,epochs)
            exact = analytical_trajectory(a,y,eta,epochs)
            errors = np.max(np.abs(states-exact),axis=1)
            scaled_errors = errors / np.maximum(1., np.max(np.abs(exact),axis=1))
            if np.max(scaled_errors) > 2e-8:
                raise AssertionError("Analytical trajectory mismatch")
            losses = np.array([loss(a,y,t) for t in states])
            raw = np.array([transform.raw_parameters(t) for t in states])
            crossed = np.flatnonzero(losses <= TOLERANCE)
            theory = "convergent" if eta < bound else ("boundary" if eta == bound else "divergent")
            for i, (t, b, l, e) in enumerate(zip(states, raw, losses, errors)):
                trajectory.append(dict(geometry=geo, representation=rep, rate=name, update=i,
                                       eta=eta, loss=float(l), intercept=float(b[0]),
                                       w1=float(b[1]), w2=float(b[2]), w3=float(b[3]),
                                       transformed_intercept=float(t[0]), z1=float(t[1]), z2=float(t[2]), z3=float(t[3]),
                                       analytical_error=float(e), scaled_analytical_error=float(scaled_errors[i])))
            summary.append(dict(geometry=geo, representation=rep, rate=name, eta=eta, theory=theory,
                                condition_number=kappa, spectral_radius=float(np.max(np.abs(1-eta*eig))),
                                initial_loss=float(losses[0]), final_loss=float(losses[-1]),
                                first_update_below_tolerance=int(crossed[0]) if len(crossed) else "",
                                final_intercept=float(raw[-1,0]), final_w1=float(raw[-1,1]),
                                final_w2=float(raw[-1,2]), final_w3=float(raw[-1,3]),
                                max_analytical_error=float(errors.max()),
                                max_scaled_analytical_error=float(scaled_errors.max())))
    assert max(c["absolute_error"] for c in checks) < 1e-6
    assert max(s["max_svd_parameter_error"] for s in solvers) < 1e-8
    assert max(s["max_normal_parameter_error"] for s in solvers) < 1e-8
    for name, rows in [("summary",summary), ("trajectories",trajectory),
                       ("gradient_checks",checks), ("geometry",geometries), ("solver_checks",solvers)]:
        write_csv(output_dir / f"{name}.csv", rows)
    for geo in ("orthogonal", "correlated"):
        x,y=dataset(geo)
        write_csv(output_dir / f"dataset_{geo}.csv", [
            dict(x1=float(r[0]), x2=float(r[1]), x3=float(r[2]), y=float(t)) for r,t in zip(x,y)])
    rank = rank_diagnostic()
    (output_dir/"rank_deficient.json").write_text(json.dumps(rank,indent=2)+"\n",encoding="utf-8")
    meta = dict(updates=epochs, runs=len(summary), states=len(trajectory), gradient_checks=len(checks),
                tolerance=TOLERANCE, numpy_version=np.__version__, reference_parameters=TRUE_THETA.tolist(),
                loss_convention="mean squared error, no factor of 1/2", seed=None)
    (output_dir/"run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    from .visualize import plot_results
    plot_results(output_dir, summary, trajectory, geometries)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=HERE/"results")
    args = parser.parse_args()
    meta = run(args.output_dir, args.epochs)
    print(f"Completed {meta['runs']} runs, {meta['states']} recorded states and {meta['gradient_checks']} gradient checks.")
    print("Analytical trajectories, numerical gradients and independent solvers: PASS")
    print(f"Evidence: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
