"""Experiment 04: full-batch, vectorized backpropagation using NumPy only."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACTIVATIONS = ("tanh", "sigmoid", "identity")
DATASETS = ("xor", "linear")
INITIALIZATIONS = ("fixed", "zero", "saturated")
SHAPES = ((2, 4), (1, 4), (4, 1), (1, 1))
NAMES = ("W1", "b1", "W2", "b2")
PARAMETER_NAMES = tuple(f"{name}_{i}_{j}" for name, shape in zip(NAMES, SHAPES)
                        for i in range(shape[0]) for j in range(shape[1]))
RUNS = (
    ("xor_tanh", "xor", "tanh", "fixed", 1.0),
    ("xor_tanh_slow", "xor", "tanh", "fixed", 0.05),
    ("xor_sigmoid", "xor", "sigmoid", "fixed", 1.0),
    ("xor_identity", "xor", "identity", "fixed", 1.0),
    ("xor_zero", "xor", "tanh", "zero", 1.0),
    ("xor_saturated", "xor", "tanh", "saturated", 1.0),
    ("linear_identity", "linear", "identity", "fixed", 1.0),
)


@dataclass(frozen=True)
class Parameters:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    def arrays(self):
        return self.W1, self.b1, self.W2, self.b2

    def flat(self):
        return np.concatenate([a.ravel() for a in self.arrays()])

    @classmethod
    def from_flat(cls, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (17,) or not np.isfinite(values).all():
            raise ValueError("Expected 17 finite parameters")
        return cls(*(a.reshape(shape).copy() for a, shape in
                     zip(np.split(values, [8, 12, 16]), SHAPES)))


@dataclass(frozen=True)
class Forward:
    z1: np.ndarray
    h: np.ndarray
    z2: np.ndarray
    p: np.ndarray


def dataset(kind):
    if kind not in DATASETS:
        raise ValueError("Unknown dataset")
    x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    y = (x[:, 0] * x[:, 1] < 0) if kind == "xor" else (x[:, 0] > 0)
    return x, y.astype(float)[:, None]


def initialize(kind="fixed"):
    if kind not in INITIALIZATIONS:
        raise ValueError("Unknown initialization")
    if kind == "zero":
        return Parameters.from_flat(np.zeros(17))
    scale = 10. if kind == "saturated" else 1.
    return Parameters(scale * np.array([[.19, -.32, -.64, -.68],
                                       [.44, .58, .15, .32]]),
                      scale * np.array([[.04, .44, .32, -.5]]),
                      np.array([[.5], [-.65], [.32], [-.45]]),
                      np.array([[.1]]))


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def activate(z, kind):
    if kind == "tanh":
        return np.tanh(z)
    if kind == "sigmoid":
        return sigmoid(z)
    if kind == "identity":
        return z
    raise ValueError("Unknown activation")


def activation_derivative(z, kind):
    # Equivalent to 1 - tanh(z)^2 or sigmoid(z)*(1-sigmoid(z)).
    # These forms avoid cancellation when the activation is saturated.
    if kind == "tanh":
        e = np.exp(-2 * np.abs(z))
        return 4 * e / (1 + e)**2
    if kind == "sigmoid":
        return sigmoid(z) * sigmoid(-z)
    if kind == "identity":
        return np.ones_like(z)
    raise ValueError("Unknown activation")


def forward(x, theta, kind="tanh"):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite n by 2 input")
    if any(a.shape != shape or not np.isfinite(a).all()
           for a, shape in zip(theta.arrays(), SHAPES)):
        raise ValueError("Invalid parameter shapes or values")
    z1 = x @ theta.W1 + theta.b1
    h = activate(z1, kind)
    z2 = h @ theta.W2 + theta.b2
    return Forward(z1, h, z2, sigmoid(z2))


def loss_from_logits(z, y):
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    if z.shape != y.shape or z.size == 0 or not np.isfinite(z).all():
        raise ValueError("Logits and targets must have the same nonempty finite shape")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Targets must be binary")
    return float(np.mean(np.logaddexp(0., (1 - 2*y) * z)))


def loss(x, y, theta, kind="tanh"):
    return loss_from_logits(forward(x, theta, kind).z2, y)


def gradients(x, y, theta, kind="tanh", cache=None):
    cache = forward(x, theta, kind) if cache is None else cache
    loss_from_logits(cache.z2, y)  # validate targets
    d2 = np.where(y == 1, -sigmoid(-cache.z2), cache.p) / len(x)
    d1 = (d2 @ theta.W2.T) * activation_derivative(cache.z1, kind)
    return Parameters(x.T @ d1, d1.sum(axis=0, keepdims=True),
                      cache.h.T @ d2, d2.sum(axis=0, keepdims=True))


def update(theta, grad, eta):
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("Learning rate must be finite and positive")
    return Parameters(*(a - eta*g for a, g in zip(theta.arrays(), grad.arrays())))


def scalar_forward(x, theta, kind):
    """Independent scalar loops; no matrix multiplication or vectorized forward."""
    import math
    def logistic(v):
        e = math.exp(-abs(v))
        return 1/(1+e) if v >= 0 else e/(1+e)
    z1, h, z2, p = [], [], [], []
    for row in x:
        z = [float(theta.b1[0, j]) + sum(float(row[k]*theta.W1[k, j])
             for k in range(2)) for j in range(4)]
        a = [math.tanh(v) if kind == "tanh" else logistic(v) if kind == "sigmoid"
             else v for v in z]
        q = float(theta.b2[0, 0]) + sum(a[j]*float(theta.W2[j, 0]) for j in range(4))
        z1.append(z); h.append(a); z2.append([q]); p.append([logistic(q)])
    return Forward(*(np.array(a) for a in (z1, h, z2, p)))


def finite_difference(x, y, theta, kind, epsilon=1e-5):
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    base = theta.flat()
    values = []
    for k in range(len(base)):
        shift = np.zeros_like(base); shift[k] = epsilon
        values.append((loss(x, y, Parameters.from_flat(base+shift), kind) -
                       loss(x, y, Parameters.from_flat(base-shift), kind))/(2*epsilon))
    return Parameters.from_flat(values)


def prediction(cache):
    # A tie tolerance makes near-zero logits reproducible across BLAS/JS.
    return (cache.z2 >= -1e-12).astype(int)


def constructive_xor():
    return Parameters(np.array([[2., 2., 0., 0.], [2., 2., 0., 0.]]),
                      np.array([[2., -2., 0., 0.]]),
                      np.array([[5.], [-5.], [0.], [0.]]), np.array([[-5.]]))


def train(data, kind, init, eta, epochs=500, run="custom"):
    if not isinstance(epochs, int) or epochs < 0:
        raise ValueError("epochs must be a nonnegative integer")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("Learning rate must be finite and positive")
    x, y = dataset(data)
    theta = initialize(init)
    rows = []
    for epoch in range(epochs+1):
        f = forward(x, theta, kind)
        g = gradients(x, y, theta, kind, f)
        rows.append(dict(run=run, epoch=epoch,
                         loss=loss_from_logits(f.z2, y),
                         accuracy=float(np.mean(prediction(f) == y)),
                         hidden_grad_norm=float(np.linalg.norm(np.concatenate([g.W1.ravel(), g.b1.ravel()]))),
                         output_grad_norm=float(np.linalg.norm(np.concatenate([g.W2.ravel(), g.b2.ravel()]))),
                         mean_hidden_derivative=float(activation_derivative(f.z1, kind).mean()),
                         **dict(zip(PARAMETER_NAMES, theta.flat().tolist()))))
        if epoch != epochs:
            theta = update(theta, g, eta)
    return rows, theta


def verification():
    grad_rows, forward_rows = [], []
    for data in DATASETS:
        x, y = dataset(data)
        for kind in ACTIVATIONS:
            theta = initialize()
            for probe in (0, 3):
                if probe:
                    for _ in range(3):
                        theta = update(theta, gradients(x, y, theta, kind), .3)
                f, s = forward(x, theta, kind), scalar_forward(x, theta, kind)
                err = max(float(np.max(np.abs(getattr(f, k)-getattr(s, k))))
                          for k in ("z1", "h", "z2", "p"))
                forward_rows.append(dict(dataset=data, activation=kind, updates=probe,
                                         max_abs_error=err, passed=err < 1e-12))
                a = gradients(x, y, theta, kind).flat()
                b = finite_difference(x, y, theta, kind).flat()
                for name, av, bv in zip(PARAMETER_NAMES, a, b):
                    err = float(abs(av-bv))
                    grad_rows.append(dict(dataset=data, activation=kind, updates=probe,
                                          parameter=name, analytical=float(av), numerical=float(bv),
                                          abs_error=err, passed=err < 1e-7))
    return grad_rows, forward_rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(output_dir, epochs=500):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, summary, predictions = [], [], []
    for name, data, kind, init, eta in RUNS:
        rows, theta = train(data, kind, init, eta, epochs, name)
        all_rows.extend(rows)
        start, end = rows[0], rows[-1]
        summary.append(dict(run=name, dataset=data, activation=kind, initialization=init,
                            eta=eta, updates=epochs, initial_loss=start["loss"],
                            final_loss=end["loss"], final_accuracy=end["accuracy"],
                            first_perfect_epoch=next((r["epoch"] for r in rows if r["accuracy"] == 1), ""),
                            initial_hidden_grad_norm=start["hidden_grad_norm"],
                            initial_mean_hidden_derivative=start["mean_hidden_derivative"]))
        x, y = dataset(data)
        f = forward(x, theta, kind)
        for i in range(len(x)):
            predictions.append(dict(run=name, x1=x[i,0], x2=x[i,1], target=int(y[i,0]),
                                    logit=f.z2[i,0], probability=f.p[i,0],
                                    prediction=int(prediction(f)[i,0])))
    grad_rows, forward_rows = verification()
    x, y = dataset("xor")
    f = forward(x, constructive_xor(), "tanh")
    reference = [dict(x1=x[i,0], x2=x[i,1], target=int(y[i,0]),
                      logit=f.z2[i,0], probability=f.p[i,0],
                      prediction=int(prediction(f)[i,0])) for i in range(len(x))]
    for data in DATASETS:
        x, y = dataset(data)
        write_csv(output_dir/f"dataset_{data}.csv",
                  [dict(x1=a, x2=b, target=int(c)) for (a,b),c in zip(x,y.ravel())])
    for filename, rows in (("summary.csv",summary), ("trajectories.csv",all_rows),
                           ("predictions.csv",predictions), ("gradient_checks.csv",grad_rows),
                           ("forward_checks.csv",forward_rows), ("constructive_reference.csv",reference)):
        write_csv(output_dir/filename, rows)
    passed = all(r["passed"] for r in grad_rows+forward_rows) and all(
        r["prediction"] == r["target"] for r in reference)
    metadata = dict(epochs=epochs, runs=len(RUNS), states=len(all_rows),
                    gradient_checks=len(grad_rows), forward_checks=len(forward_rows),
                    epsilon=1e-5, gradient_tolerance=1e-7, forward_tolerance=1e-12,
                    max_gradient_error=max(r["abs_error"] for r in grad_rows),
                    max_forward_error=max(r["max_abs_error"] for r in forward_rows),
                    verification_passed=passed, numpy_version=np.__version__)
    (output_dir/"run_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    if not passed:
        raise RuntimeError("Numerical verification failed")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE/"results")
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    meta = run_experiment(args.output_dir, args.epochs)
    print(f"Completed {meta['runs']} runs, {meta['states']} recorded states, "
          f"{meta['gradient_checks']} gradient checks and {meta['forward_checks']} scalar forward checks.")
    print("Numerical gradients, scalar forward propagation and constructive XOR reference: PASS")
    print(f"Evidence: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
