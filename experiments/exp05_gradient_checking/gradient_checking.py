"""Experiment 05: numerical differentiation and gradient auditing of prior studies."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from experiments.exp01_gradient_descent import gradient_descent as e1
from experiments.exp02_multivariable_linear_regression import multivariable_linear_regression as e2
from experiments.exp03_logistic_regression import logistic_regression as e3
from experiments.exp04_neural_network_backpropagation import neural_network_backpropagation as e4

HERE = Path(__file__).resolve().parent
SCALAR_METHODS = ("forward", "central", "richardson")
SCALAR_FUNCTIONS = ("exponential", "quadratic")
PRECISIONS = ("float64", "float32")
SCALAR_EXPONENTS = tuple(range(0, -17, -1))
MODEL_EXPONENTS = tuple(range(-1, -9, -1))
AUDIT_H = 1e-5
ATOL, RTOL = 1e-7, 1e-5
FAULTS = ("correct", "sign_flip", "scale_mismatch", "zero_component")


@dataclass(frozen=True)
class Objective:
    name: str
    labels: tuple[str, ...]
    loss: Callable[[np.ndarray], float]
    gradient: Callable[[np.ndarray], np.ndarray]
    initial: np.ndarray
    second: np.ndarray
    batch_size: int

    def probe(self, index):
        if index not in (0, 1):
            raise ValueError("Probe must be 0 or 1")
        return (self.initial if index == 0 else self.second).copy()


def objectives():
    """Bind actual loss and gradient functions from Experiments 01–04."""
    x2, y2 = e2.dataset("correlated")
    a2 = e2.design_matrix(x2)
    a3, y3 = e3.dataset("overlap")
    out = [
        Objective("exp01_scalar_mse", ("w", "b"),
                  lambda t: e1.loss_function(*t),
                  lambda t: np.array(e1.calculate_gradients(*t)),
                  np.array([.6, -.4]), np.array([2.4, 1.1]), len(e1.X)),
        Objective("exp02_correlated_mse", ("intercept", "w1", "w2", "w3"),
                  lambda t: e2.loss(a2, y2, t), lambda t: e2.gradient(a2, y2, t),
                  np.array([.3, -.4, .2, .1]), np.array([1.2, 1.4, -.6, 2.]), len(y2)),
        Objective("exp03_ridge_logistic", ("intercept", "w1", "w2"),
                  lambda t: e3.objective(a3, y3, t, .1),
                  lambda t: e3.gradient(a3, y3, t, .1),
                  np.array([.2, -.3, .5]), np.array([-.1, .9, .7]), len(y3)),
    ]
    for data, act in (("xor", "tanh"), ("linear", "sigmoid")):
        x, y = e4.dataset(data)
        start = e4.initialize()

        def loss(t, x=x, y=y, act=act):
            return e4.loss(x, y, e4.Parameters.from_flat(t), act)

        def grad(t, x=x, y=y, act=act):
            return e4.gradients(x, y, e4.Parameters.from_flat(t), act).flat()

        first = start.flat()
        second = first.copy()
        for _ in range(3):
            second = second - .3 * grad(second)
        out.append(Objective(f"exp04_{data}_{act}", e4.PARAMETER_NAMES,
                             loss, grad, first, second, len(y)))
    return out


def step_value(h):
    h = float(h)
    if not math.isfinite(h) or h <= 0:
        raise ValueError("Step must be finite and strictly positive")
    return h


def scalar_sample(function, precision, method, h, x=.7):
    """Scalar arithmetic explicitly uses requested dtype, including subtraction."""
    if function not in SCALAR_FUNCTIONS or precision not in PRECISIONS or method not in SCALAR_METHODS:
        raise ValueError("Unknown scalar configuration")
    h = step_value(h)
    dtype = np.float32 if precision == "float32" else np.float64
    x, step = dtype(x), dtype(h)
    if not np.isfinite(x) or not np.isfinite(step) or step == 0:
        raise ValueError("Point and encoded step must be finite and step nonzero")
    f = np.exp if function == "exponential" else np.square
    reference = math.exp(float(x)) if function == "exponential" else 2 * float(x)
    plus, minus = dtype(x + step), dtype(x - step)
    half = dtype(step / dtype(2))
    points = [plus] if method == "forward" else [plus, minus]
    if method == "richardson":
        points += [dtype(x + half), dtype(x - half)]
    # Require all intended evaluation points (and base) to be distinct.
    valid = len(set(float(v) for v in points + [x])) == len(points) + 1
    row = dict(function=function, precision=precision, method=method, exponent=None,
               h=h, encoded_x=float(x), encoded_h=float(step), reference=reference,
               estimate=None, abs_error=None, relative_error=None,
               valid=valid, reason="" if valid else "collapsed perturbation",
               evaluations=2 if method != "richardson" else 4)
    if not valid:
        return row
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if method == "forward":
            estimate = dtype((f(plus) - f(x)) / step)
        else:
            central = dtype((f(plus) - f(minus)) / (dtype(2)*step))
            if method == "central":
                estimate = central
            else:
                smaller = dtype((f(points[2]) - f(points[3])) / (dtype(2)*half))
                estimate = dtype((dtype(4)*smaller - central) / dtype(3))
    if not np.isfinite(estimate):
        row.update(valid=False, reason="non-finite estimate")
        return row
    error = abs(float(estimate) - reference)
    row.update(estimate=float(estimate), abs_error=error,
               relative_error=error/max(abs(reference), np.finfo(float).tiny))
    return row


def scalar_sweep():
    rows = []
    for f in SCALAR_FUNCTIONS:
        for precision in PRECISIONS:
            for method in SCALAR_METHODS:
                for exponent in SCALAR_EXPONENTS:
                    row = scalar_sample(f, precision, method, 10.**exponent)
                    row["exponent"] = exponent
                    rows.append(row)
    return rows


def finite_difference(loss, theta, h=AUDIT_H):
    """Central differences with independent loss calls and nominal denominator."""
    h = step_value(h)
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 1 or theta.size == 0 or not np.all(np.isfinite(theta)):
        raise ValueError("Expected nonempty finite parameter vector")
    result = np.empty_like(theta)
    for j in range(len(theta)):
        plus, minus = theta.copy(), theta.copy()
        plus[j] += h
        minus[j] -= h
        if plus[j] == theta[j] or minus[j] == theta[j]:
            raise ValueError("Perturbation collapsed at coordinate " + str(j))
        result[j] = (loss(plus) - loss(minus))/(2*h)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Non-finite numerical derivative")
    return result


def candidate_gradient(exact, fault, batch_size):
    """Inject four deterministic hypotheses; never mutate a prior implementation."""
    g = np.array(exact, dtype=float, copy=True)
    if fault not in FAULTS:
        raise ValueError("Unknown fault")
    j = int(np.argmax(np.abs(g)))
    if fault == "sign_flip":
        g[j] *= -1
    elif fault == "scale_mismatch":
        g *= batch_size
    elif fault == "zero_component":
        g[j] = 0
    return g


def error_metrics(analytical, numerical, atol=ATOL, rtol=RTOL):
    a, n = np.asarray(analytical, dtype=float), np.asarray(numerical, dtype=float)
    if a.shape != n.shape or a.size == 0 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(n)):
        raise ValueError("Gradient shapes and finite values must match")
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol <= 0 or rtol < 0:
        raise ValueError("Require positive absolute and nonnegative relative tolerance")
    difference = np.abs(a-n)
    threshold = atol + rtol*np.maximum(np.abs(a), np.abs(n))
    ratio = difference/threshold
    return difference, threshold, ratio


def direction_set(size):
    if size < 1:
        raise ValueError("Size must be positive")
    raw = (
        ("ones", np.ones(size)),
        ("alternating", (-1.)**np.arange(size)),
        ("ramp", np.arange(1, size+1, dtype=float)),
    )
    return [(name, v/np.linalg.norm(v)) for name, v in raw]


def directional_difference(loss, theta, direction, h=AUDIT_H):
    h = step_value(h)
    t, v = np.asarray(theta, dtype=float), np.asarray(direction, dtype=float)
    if (t.ndim != 1 or t.shape != v.shape or not np.all(np.isfinite(t))
            or not np.all(np.isfinite(v)) or not np.isclose(np.linalg.norm(v), 1, atol=1e-12, rtol=0)):
        raise ValueError("Direction must be a matching finite unit vector")
    plus, minus = t+h*v, t-h*v
    if np.array_equal(plus, t) or np.array_equal(minus, t):
        raise ValueError("Directional perturbation collapsed")
    result = (loss(plus)-loss(minus))/(2*h)
    if not np.isfinite(result):
        raise FloatingPointError("Non-finite directional derivative")
    return float(result)


def model_audit(objs=None):
    """Model h sweep, 4 hypotheses, and directional checks for each probe."""
    objs = objectives() if objs is None else objs
    sweeps, checks, summaries, directions = [], [], [], []
    for obj in objs:
        for probe in (0, 1):
            t = obj.probe(probe)
            g = obj.gradient(t)
            for exponent in MODEL_EXPONENTS:
                h = 10.**exponent
                n = finite_difference(obj.loss, t, h)
                d, _, r = error_metrics(g, n)
                sweeps.append(dict(model=obj.name, probe=probe, exponent=exponent, h=h,
                                   max_abs_error=float(d.max()), max_tolerance_ratio=float(r.max()),
                                   passed=bool(np.all(r <= 1))))
            numerical = finite_difference(obj.loss, t)
            for fault in FAULTS:
                proposed = candidate_gradient(g, fault, obj.batch_size)
                d, tol, ratio = error_metrics(proposed, numerical)
                for j, label in enumerate(obj.labels):
                    checks.append(dict(model=obj.name, probe=probe, fault=fault, coordinate=label,
                                       parameter=float(t[j]), analytical=float(proposed[j]),
                                       numerical=float(numerical[j]), abs_error=float(d[j]),
                                       tolerance=float(tol[j]), ratio=float(ratio[j]),
                                       passed=bool(ratio[j] <= 1)))
                summaries.append(dict(model=obj.name, probe=probe, fault=fault,
                                      coordinates=len(t), failed_components=int(np.sum(ratio > 1)),
                                      max_abs_error=float(d.max()), max_ratio=float(ratio.max()),
                                      worst_coordinate=obj.labels[int(np.argmax(ratio))],
                                      passed=bool(np.all(ratio <= 1))))
                for name, v in direction_set(len(t)):
                    analytic = float(np.dot(proposed,v))
                    numeric = directional_difference(obj.loss,t,v)
                    delta, tolerance, r = error_metrics([analytic],[numeric])
                    directions.append(dict(model=obj.name, probe=probe, fault=fault, direction=name,
                                           analytical=analytic, numerical=numeric, abs_error=float(delta[0]),
                                           tolerance=float(tolerance[0]), ratio=float(r[0]), passed=bool(r[0]<=1)))
    return sweeps, checks, summaries, directions


def descent_study(obj=None):
    """Evaluate true loss along normalized negative gradient and its reverse."""
    obj = objectives()[3] if obj is None else obj
    t, rows = obj.probe(0), []
    g = obj.gradient(t)
    norm = float(np.linalg.norm(g))
    if norm == 0:
        raise ValueError("Descent study requires non-stationary probe")
    start = obj.loss(t)
    for name, v in (("descent", -g/norm), ("ascent", g/norm)):
        slope = float(g @ v)
        for h in (.1, .01, .001, .0001):
            change = float(obj.loss(t+h*v)-start)
            predicted = h*slope
            rows.append(dict(model=obj.name, direction=name, h=h, start_loss=start,
                             predicted_change=predicted, actual_change=change,
                             remainder=abs(change-predicted)))
    return rows


def edge_cases():
    # At the kink of |x|, centered difference equals zero despite no derivative.
    h = 1e-4
    f = abs
    forward = (f(h)-f(0))/h
    backward = (f(0)-f(-h))/h
    central = (f(h)-f(-h))/(2*h)
    # A directional check may be blind to a gradient error perpendicular to v.
    true = np.array([2., 4.])
    proposed = true + np.array([1., -1.])
    v = np.ones(2)/np.sqrt(2)
    loss = lambda t: float(t @ t)
    t = np.array([1., 2.])
    numerical = finite_difference(loss,t)
    _, _, ratio = error_metrics(proposed,numerical)
    directional = directional_difference(loss,t,v)
    _, _, r = error_metrics([float(proposed@v)],[directional])
    return dict(kink=dict(h=h, forward=forward, backward=backward, central=central,
                          differentiable=False),
                directional_blind_spot=dict(true_gradient=true.tolist(), proposed=proposed.tolist(),
                                            direction=v.tolist(), numerical_derivative=directional,
                                            coordinate_pass=bool(np.all(ratio<=1)),
                                            direction_pass=bool(r[0]<=1)))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scalar = scalar_sweep()
    sweeps, checks, summaries, directions = model_audit()
    descent = descent_study()
    edges = edge_cases()
    best = []
    for f in SCALAR_FUNCTIONS:
        for p in PRECISIONS:
            for m in SCALAR_METHODS:
                group = [r for r in scalar if (r["function"],r["precision"],r["method"])==(f,p,m)]
                winner = min((r for r in group if r["valid"]), key=lambda r:r["abs_error"])
                best.append(dict(function=f, precision=p, method=m, best_h=winner["h"],
                                 min_abs_error=winner["abs_error"], invalid_steps=sum(not r["valid"] for r in group)))
    for name, rows in (("scalar_sweep.csv",scalar), ("scalar_best.csv",best),
                       ("model_step_sweep.csv",sweeps), ("coordinate_checks.csv",checks),
                       ("audit_summary.csv",summaries), ("directional_checks.csv",directions),
                       ("descent_validation.csv",descent)):
        write_csv(out/name, rows)
    (out/"edge_cases.json").write_text(json.dumps(edges, indent=2)+"\n",encoding="utf-8")
    correct = [r for r in summaries if r["fault"]=="correct"]
    faulty = [r for r in summaries if r["fault"]!="correct"]
    good_dir = [r for r in directions if r["fault"]=="correct"]
    bad_dir = [r for r in directions if r["fault"]!="correct"]
    good_checks = [r for r in checks if r["fault"]=="correct"]
    verified = (all(r["passed"] for r in correct+good_dir)
                and all(not r["passed"] for r in faulty)
                and all(r["actual_change"]<0 if r["direction"]=="descent" else r["actual_change"]>0 for r in descent)
                and edges["directional_blind_spot"]["direction_pass"]
                and not edges["directional_blind_spot"]["coordinate_pass"]
                and edges["kink"]["forward"] != edges["kink"]["backward"])
    meta = dict(scalar_rows=len(scalar), scalar_invalid=sum(not r["valid"] for r in scalar),
                model_step_rows=len(sweeps), coordinate_rows=len(checks), correct_coordinates=len(good_checks),
                correct_audits=len(correct), passed_correct_audits=sum(r["passed"] for r in correct),
                faulty_audits=len(faulty), detected_faulty_audits=sum(not r["passed"] for r in faulty),
                directional_rows=len(directions), correct_directions=len(good_dir),
                passed_correct_directions=sum(r["passed"] for r in good_dir),
                detected_faulty_directions=sum(not r["passed"] for r in bad_dir),
                faulty_directions=len(bad_dir), descent_rows=len(descent),
                max_correct_abs_error=max(r["abs_error"] for r in good_checks),
                max_correct_ratio=max(r["ratio"] for r in good_checks), audit_h=AUDIT_H,
                atol=ATOL, rtol=RTOL, numpy_version=np.__version__, verification_passed=bool(verified))
    (out/"run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    if not verified:
        raise RuntimeError("Gradient audit verification failed; inspect evidence")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE/"results")
    args = parser.parse_args()
    m = run_experiment(args.output_dir)
    print(f"Completed {m['scalar_rows']} scalar sweep rows, {m['model_step_rows']} model step rows, "
          f"{m['coordinate_rows']} coordinate checks and {m['directional_rows']} directional checks.")
    print(f"Correct audits: {m['passed_correct_audits']}/{m['correct_audits']}; "
          f"injected faults detected: {m['detected_faulty_audits']}/{m['faulty_audits']}.")
    print("Finite differences, gradient fault detection and descent validation: PASS")
    print(f"Evidence: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
