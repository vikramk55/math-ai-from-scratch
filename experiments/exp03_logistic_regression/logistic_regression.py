"""Binary logistic regression: stable likelihood, curvature, and separation.

Run from the repository root with python -m experiments.exp03_logistic_regression.logistic_regression.
NumPy supplies array arithmetic; no ML estimator or automatic differentiation is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_EPOCHS = 200
TRUE_THETA = np.array([0., np.log(2.), np.log(3.)])
RIDGE = .1
PENALTY = np.array([0., 1., 1.])  # intercept is not penalized
GROUPS = [(-1., -1., 1, 7), (-1., 1., 3, 5),
          (1., -1., 2, 5), (1., 1., 6, 7)]


@dataclass(frozen=True)
class RunSpec:
    name: str
    geometry: str
    rate: float
    ridge: float


RUNS = [
    RunSpec("overlap_slow", "overlap", .1, 0.),
    RunSpec("overlap_base", "overlap", 1., 0.),
    RunSpec("overlap_safe", "overlap", 6., 0.),
    RunSpec("overlap_aggressive", "overlap", 20., 0.),
    RunSpec("overlap_ridge", "overlap", 1., RIDGE),
    RunSpec("separable_unregularized", "separable", 1., 0.),
    RunSpec("separable_ridge", "separable", 1., RIDGE),
]


def dataset(geometry: str) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed intercept-augmented design and binary labels."""
    if geometry == "overlap":
        a, y = [], []
        for x1, x2, positives, total in GROUPS:
            a.extend([[1., x1, x2]] * total)
            y.extend([1.] * positives + [0.] * (total - positives))
        return np.asarray(a), np.asarray(y)
    if geometry == "separable":
        a = np.array([[1., x1, x2] for x1 in (-1., 1.) for x2 in (-1., 1.)])
        return a, (a[:, 2] > 0).astype(float)
    raise ValueError("Unknown dataset geometry")


def sigmoid(z):
    """Stable sigmoid: exponent is always nonpositive."""
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def probabilities(a, theta):
    return sigmoid(a @ theta)


def binary_cross_entropy(a, y, theta):
    """Stable logit-space negative log likelihood, averaged over observations."""
    z = a @ theta
    return float(np.mean(np.logaddexp(0., (1 - 2*y)*z)))


def objective(a, y, theta, ridge=0.):
    return binary_cross_entropy(a, y, theta) + .5*ridge*float(np.dot(PENALTY*theta, theta))


def gradient(a, y, theta, ridge=0.):
    z = a @ theta
    # Avoid subtracting two very close numbers for a confident correct prediction.
    residual = np.where(y == 1, -sigmoid(-z), sigmoid(z))
    return a.T @ residual / len(y) + ridge*PENALTY*theta


def hessian(a, theta, ridge=0.):
    z = a @ theta
    weights = sigmoid(z)*sigmoid(-z)
    return a.T @ (weights[:, None]*a) / len(a) + ridge*np.diag(PENALTY)


def smoothness(a, ridge=0.):
    """Global Hessian spectral upper bound, not an exact instability threshold."""
    upper = np.linalg.eigvalsh(a.T @ a / (4*len(a)) + ridge*np.diag(PENALTY))[-1]
    return float(upper), float(2/upper)


def finite_difference_gradient(a, y, theta, ridge=0., eps=1e-5):
    directions = np.eye(len(theta))*eps
    return np.array([(objective(a,y,theta+d,ridge)-objective(a,y,theta-d,ridge))/(2*eps)
                     for d in directions])


def finite_difference_hessian(a, y, theta, ridge=0., eps=1e-5):
    directions = np.eye(len(theta))*eps
    return np.column_stack([(gradient(a,y,theta+d,ridge)-gradient(a,y,theta-d,ridge))/(2*eps)
                            for d in directions])


def metrics(y, p, threshold=.5):
    """Threshold-dependent label metrics plus threshold-independent Brier score."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    pred = p >= threshold
    truth = y == 1
    tp = int(np.sum(pred & truth))
    tn = int(np.sum(~pred & ~truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp+tn)/len(y),
                precision=precision, recall=recall, f1=f1,
                brier=float(np.mean((p-y)**2)))


def descent(a, y, rate, epochs, ridge=0., theta0=None):
    """All iterates, from state zero through the final update."""
    if epochs < 0 or rate <= 0 or ridge < 0 or not np.isfinite([rate, ridge]).all():
        raise ValueError("Use nonnegative updates/penalty and a positive finite rate")
    theta = np.zeros(a.shape[1]) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    states = [theta.copy()]
    for _ in range(epochs):
        theta -= rate*gradient(a, y, theta, ridge)
        if not np.isfinite(theta).all():
            raise FloatingPointError("Nonfinite parameter update")
        states.append(theta.copy())
    return np.asarray(states)


def newton_reference(a, y, ridge=0., tolerance=1e-12, max_steps=100):
    """Safeguarded second-order reference for problems with a finite optimum."""
    if ridge == 0 and len(y) == 4 and np.all(y == (a[:,2] > 0)):
        raise ValueError("The separable unpenalized study has no finite optimum")
    theta = np.zeros(a.shape[1])
    for step in range(max_steps+1):
        g = gradient(a, y, theta, ridge)
        if np.linalg.norm(g, np.inf) <= tolerance:
            return theta, step
        direction = np.linalg.solve(hessian(a,theta,ridge), g)
        old = objective(a,y,theta,ridge)
        alpha = 1.
        # Armijo backtracking; no explicit Hessian inverse.
        while alpha >= 2**-30:
            candidate = theta-alpha*direction
            if objective(a,y,candidate,ridge) <= old-1e-4*alpha*float(g@direction)+1e-15:
                theta = candidate
                break
            alpha *= .5
        else:
            raise RuntimeError("Newton line search failed")
    raise RuntimeError("Newton reference failed to converge")


def separable_ridge_reference(ridge=RIDGE):
    """Symmetry reduces the penalized separable problem to a scalar root.
    Independent bisection of ridge*w - sigmoid(-w), not gradient descent/Newton.
    """
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("A finite positive ridge penalty is required")
    lo, hi = 0., 1.
    while ridge*hi < float(sigmoid(-hi)):
        hi *= 2
    for _ in range(90):
        mid = (lo+hi)/2
        if ridge*mid < float(sigmoid(-mid)):
            lo = mid
        else:
            hi = mid
    return np.array([0., 0., (lo+hi)/2])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path, epochs: int = DEFAULT_EPOCHS):
    if not 1 <= epochs <= 2000:
        raise ValueError("Use 1 to 2000 updates")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = {g: dataset(g) for g in ("overlap", "separable")}
    refs, ref_rows, grad_rows, hess_rows, curvature_rows = {}, [], [], [], []
    for geometry, ridge in [(g,r) for g in data for r in (0.,RIDGE)]:
        a,y = data[geometry]
        upper, bound = smoothness(a,ridge)
        at_zero = np.linalg.eigvalsh(hessian(a,np.zeros(3),ridge))
        curvature_rows.append(dict(geometry=geometry,ridge=ridge,lambda_min_at_zero=float(at_zero[0]),
            lambda_max_at_zero=float(at_zero[-1]),global_upper=upper,sufficient_rate_limit=bound))
        if geometry == "separable" and ridge == 0:
            ref_rows.append(dict(geometry=geometry,ridge=ridge,reference="no finite optimum",
                b="",w1="",w2="",objective="",gradient_inf="",newton_steps="",independent_error=""))
        else:
            ref, steps = newton_reference(a,y,ridge)
            refs[(geometry,ridge)] = ref
            known = TRUE_THETA if geometry=="overlap" and ridge==0 else (
                separable_ridge_reference(ridge) if geometry=="separable" else None)
            err = float(np.max(np.abs(ref-known))) if known is not None else ""
            if known is not None:
                np.testing.assert_allclose(ref,known,atol=1e-10)
            assert np.linalg.norm(gradient(a,y,ref,ridge),np.inf) < 1e-10
            ref_rows.append(dict(geometry=geometry,ridge=ridge,reference="damped Newton",
                b=float(ref[0]),w1=float(ref[1]),w2=float(ref[2]),objective=objective(a,y,ref,ridge),
                gradient_inf=float(np.linalg.norm(gradient(a,y,ref,ridge),np.inf)),
                newton_steps=steps,independent_error=err))
        for point,t in [("zero",np.zeros(3)),("probe",np.array([.3,-.7,1.1]))]:
            g = gradient(a,y,t,ridge)
            fd = finite_difference_gradient(a,y,t,ridge)
            h = hessian(a,t,ridge)
            fdh = finite_difference_hessian(a,y,t,ridge)
            for j in range(3):
                grad_rows.append(dict(geometry=geometry,ridge=ridge,point=point,parameter=j,
                    analytical=float(g[j]),numerical=float(fd[j]),absolute_error=float(abs(g[j]-fd[j]))))
                for k in range(3):
                    hess_rows.append(dict(geometry=geometry,ridge=ridge,point=point,row=j,column=k,
                        analytical=float(h[j,k]),numerical=float(fdh[j,k]),absolute_error=float(abs(h[j,k]-fdh[j,k]))))
    assert max(r["absolute_error"] for r in grad_rows+hess_rows) < 1e-7
    summaries, trajectories, predictions, thresholds = [], [], [], []
    for spec in RUNS:
        a,y = data[spec.geometry]
        states = descent(a,y,spec.rate,epochs,spec.ridge)
        ref = refs.get((spec.geometry,spec.ridge))
        upper,bound = smoothness(a,spec.ridge)
        run_states = []
        for i,theta in enumerate(states):
            g = gradient(a,y,theta,spec.ridge)
            p = probabilities(a,theta)
            row = dict(run=spec.name,geometry=spec.geometry,rate=spec.rate,ridge=spec.ridge,
                update=i,b=float(theta[0]),w1=float(theta[1]),w2=float(theta[2]),
                bce=binary_cross_entropy(a,y,theta),objective=objective(a,y,theta,spec.ridge),
                weight_norm=float(np.linalg.norm(theta[1:])),
                grad_norm=float(np.linalg.norm(g)),accuracy=metrics(y,p)["accuracy"],
                reference_gap=objective(a,y,theta,spec.ridge)-objective(a,y,ref,spec.ridge) if ref is not None else "")
            run_states.append(row)
        trajectories.extend(run_states)
        theta=states[-1]; p=probabilities(a,theta)
        increases=int(np.sum(np.diff([r["objective"] for r in run_states])>1e-12))
        if spec.rate < bound:
            assert increases==0, f"Descent guarantee failed for {spec.name}"
        summaries.append(dict(run=spec.name,geometry=spec.geometry,rate=spec.rate,ridge=spec.ridge,
            sufficient_rate_limit=bound,initial_objective=run_states[0]["objective"],
            final_bce=run_states[-1]["bce"],final_objective=run_states[-1]["objective"],
            weight_norm=run_states[-1]["weight_norm"],grad_norm=run_states[-1]["grad_norm"],
            loss_increases=increases,b=float(theta[0]),w1=float(theta[1]),w2=float(theta[2]),
            reference_gap=run_states[-1]["reference_gap"],**metrics(y,p)))
        for i,(row,label,prob) in enumerate(zip(a,y,p)):
            predictions.append(dict(run=spec.name,observation=i+1,x1=float(row[1]),x2=float(row[2]),
                label=int(label),probability=float(prob),prediction=int(prob>=.5)))
        if spec.name=="overlap_safe":
            for threshold in (.2,.5,.8):
                thresholds.append(dict(run=spec.name,threshold=threshold,**metrics(y,p,threshold)))
    for name,rows in [("summary",summaries),("trajectories",trajectories),("gradient_checks",grad_rows),
                      ("hessian_checks",hess_rows),("curvature",curvature_rows),("reference_solutions",ref_rows),
                      ("predictions",predictions),("threshold_sweep",thresholds)]:
        write_csv(output_dir/f"{name}.csv",rows)
    for geometry,(a,y) in data.items():
        write_csv(output_dir/f"dataset_{geometry}.csv",[
            dict(observation=i+1,x1=float(r[1]),x2=float(r[2]),y=int(t)) for i,(r,t) in enumerate(zip(a,y))])
    metadata=dict(updates=epochs,runs=len(summaries),states=len(trajectories),gradient_checks=len(grad_rows),
                  hessian_checks=len(hess_rows),python=platform.python_version(),numpy=np.__version__,
                  threshold=.5,ridge=RIDGE,overlap_known_theta=TRUE_THETA.tolist(),seed=None,
                  objective="mean binary cross entropy plus half ridge times squared weight norm")
    (output_dir/"run_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    from .visualize import plot_results
    plot_results(output_dir, summaries, trajectories, data, refs)
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=DEFAULT_EPOCHS)
    parser.add_argument("--output-dir",type=Path,default=HERE/"results")
    args=parser.parse_args()
    meta=run(args.output_dir,args.epochs)
    print(f"Completed {meta['runs']} runs, {meta['states']} recorded states, "
          f"{meta['gradient_checks']} gradient checks and {meta['hessian_checks']} Hessian checks.")
    print("Numerical derivatives, reference solutions and sufficient descent guarantee: PASS")
    print(f"Evidence: {args.output_dir.resolve()}")


if __name__=="__main__":
    main()
