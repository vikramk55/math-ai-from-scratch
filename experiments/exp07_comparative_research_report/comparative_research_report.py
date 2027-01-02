"""Audit six deterministic studies and run three cross-study mathematical bridges."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.exp01_gradient_descent import gradient_descent as gd
from experiments.exp02_multivariable_linear_regression import multivariable_linear_regression as lr
from experiments.exp03_logistic_regression import logistic_regression as log
from experiments.exp04_neural_network_backpropagation import neural_network_backpropagation as nn
from experiments.exp06_svd_and_dimensionality_reduction import svd_and_dimensionality_reduction as svd

ROOT = Path(__file__).resolve().parents[2]
NAMES = (
    "exp01_gradient_descent", "exp02_multivariable_linear_regression",
    "exp03_logistic_regression", "exp04_neural_network_backpropagation",
    "exp05_gradient_checking", "exp06_svd_and_dimensionality_reduction",
)
LAYOUTS = {"reference": "results", "verification": "verification", "flat": ""}
ATOL, RTOL = 1e-8, 1e-8


def col(rows, key):
    """Convert a required CSV column; reject NaN/Inf instead of silently dropping."""
    values = np.asarray([float(row[key]) for row in rows])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite evidence in {key}")
    return values


def flag(value):
    if value not in {"True", "False"}:
        raise ValueError(f"Invalid Boolean evidence: {value!r}")
    return value == "True"


def pick(rows, **fields):
    matches = [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {fields}; found {len(matches)}")
    return matches[0]


class Evidence:
    """Load explicitly selected source files and record their SHA-256 digests."""
    def __init__(self, root, layout="reference"):
        self.root = Path(root)
        self.layout = LAYOUTS[layout]
        self.manifest = []

    def read(self, study, filename):
        path = self.root / NAMES[study - 1] / self.layout / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing evidence: {path}")
        raw = path.read_bytes()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            if not rows or any(None in row or None in row.values() for row in rows):
                raise ValueError(f"Empty or malformed evidence: {path}")
        self.manifest.append(dict(study=f"{study:02}", file=filename,
                                  rows=len(rows), sha256=hashlib.sha256(raw).hexdigest()))
        return rows


class Audit:
    """Record grouped checks, scaling errors by mixed absolute/relative tolerance."""
    def __init__(self):
        self.rows = []

    def close(self, study, check, actual, expected, atol=ATOL, rtol=RTOL):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        if a.shape != b.shape or a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid comparison: {study}/{check}")
        delta = np.abs(a-b)
        ratio = delta / (atol + rtol*np.abs(b))
        self.rows.append(dict(study=study, check=check, comparisons=a.size,
                              max_absolute_error=float(delta.max()), max_tolerance_ratio=float(ratio.max()),
                              atol=atol, rtol=rtol, passed=bool(np.all(ratio<=1))))

    def truth(self, study, check, values):
        a = np.atleast_1d(np.asarray(values, dtype=bool))
        self.close(study, check, a.astype(float), np.ones(a.shape), atol=0.5, rtol=0)

    def count(self, study, check, value, expected):
        self.close(study, check, [value], [expected], atol=0.5, rtol=0)


def group_rows(rows, *keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return groups


def check_states(audit, study, groups, steps, index):
    for key, rows in groups.items():
        audit.truth(study, f"{key}: ordered complete states",
                    np.array_equal(col(rows, index), np.arange(steps+1)))


def audit01(ev, a):
    s = ev.read(1, "summary.csv")
    t = ev.read(1, "trajectories.csv")
    g = ev.read(1, "gradient_checks.csv")
    a.count("01", "runs", len(s), 7)
    a.count("01", "states", len(t), 427)
    a.count("01", "gradient probe rows", len(g), 4)
    groups = group_rows(t, "learning_rate")
    a.count("01", "unique runs", len(groups), 7)
    check_states(a, "01", groups, 60, "epoch")
    expected = np.asarray([gd.closed_form(float(r["learning_rate"]), int(r["epoch"])) for r in t])
    a.close("01", "closed-form weights", col(t, "w"), expected[:, 0])
    a.close("01", "closed-form bias", col(t, "b"), expected[:, 1], atol=1e-6)
    a.close("01", "closed-form loss", col(t, "loss"), expected[:, 2])
    gradients = np.asarray([gd.calculate_gradients(float(r["w"]), float(r["b"])) for r in t])
    a.close("01", "recorded weight gradients", col(t, "dw"), gradients[:, 0])
    a.close("01", "recorded bias gradients", col(t, "db"), gradients[:, 1])
    for r in s:
        last = groups[(r["learning_rate"],)][-1]
        a.close("01", f"rate {r['learning_rate']} final loss", [float(r["final_loss"])], [float(last["loss"])])
        a.truth("01", f"rate {r['learning_rate']} stability label",
                r["theory_regime"] == gd.theory_regime(float(r["learning_rate"])))
    for field in ("dw", "db"):
        a.close("01", f"central differences {field}", col(g, f"analytic_{field}"), col(g, f"numerical_{field}"), atol=1e-7)
    return s


def audit02(ev, a):
    s = ev.read(2, "summary.csv")
    t = ev.read(2, "trajectories.csv")
    geo = ev.read(2, "geometry.csv")
    g = ev.read(2, "gradient_checks.csv")
    sol = ev.read(2, "solver_checks.csv")
    a.count("02", "runs", len(s), 8)
    a.count("02", "states", len(t), 968)
    a.count("02", "geometry rows", len(geo), 5)
    a.count("02", "gradient rows", len(g), 40)
    a.count("02", "solver rows", len(sol), 5)
    groups = group_rows(t, "geometry", "representation", "rate")
    a.count("02", "unique runs", len(groups), 8)
    check_states(a, "02", groups, 120, "update")
    for r in geo:
        x, _ = lr.dataset(r["geometry"])
        z = lr.fit_transform(x, r["representation"]).apply(x)
        design = lr.design_matrix(z)
        # Independent SVD relation, not a comparison of two calls to eigvalsh.
        eigen = np.sort(2*np.linalg.svd(design, compute_uv=False)**2/len(z))
        a.close("02", f"{r['geometry']}/{r['representation']} spectrum",
                [float(r[f"lambda_{i}"]) for i in range(1,5)], eigen)
        a.close("02", f"{r['geometry']}/{r['representation']} geometry metrics",
                [float(r[k]) for k in ("condition_number", "eta_bound", "eta_optimal")],
                [eigen[-1]/eigen[0], 2/eigen[-1], 2/(eigen[0]+eigen[-1])])
    for r in s:
        key = tuple(r[k] for k in ("geometry","representation","rate"))
        states = groups[key]
        x, y = lr.dataset(key[0])
        transform = lr.fit_transform(x, key[1])
        design = lr.design_matrix(transform.apply(x))
        theta = np.column_stack([col(states,k) for k in ("transformed_intercept","z1","z2","z3")])
        expected = lr.descent(design,y,float(r["eta"]),120)
        a.close("02", f"{key}: reexecuted trajectory", theta, expected)
        raw = np.column_stack([col(states,k) for k in ("intercept","w1","w2","w3")])
        a.close("02", f"{key}: raw prediction losses", col(states,"loss"),
                np.mean((raw@lr.design_matrix(x).T-y)**2,axis=1))
        a.close("02", f"{key}: summary loss", [float(r["final_loss"])], [float(states[-1]["loss"])])
    a.close("02", "central differences", col(g,"analytical"), col(g,"numerical"), atol=1e-7)
    a.truth("02", "normal versus SVD predictions", col(sol,"max_prediction_difference")<=1e-7)
    return s, geo



def check_logistic_trajectory(audit, run, design, y, theta, eta, ridge, bound):
    """Use full replay inside the sufficient bound; verify local steps outside it."""
    if eta < bound:
        expected = log.descent(design, y, eta, len(theta)-1, ridge)
        check = "reexecuted trajectory"
    else:
        # Outside the sufficient descent bound, tiny roundoff differences may
        # amplify through an entire replay. Check the zero initial condition
        # and each recorded transition against the same gradient update instead.
        expected = np.empty_like(theta)
        expected[0] = np.zeros(design.shape[1])
        for i, state in enumerate(theta[:-1]):
            expected[i+1] = state - eta*log.gradient(design, y, state, ridge)
        check = "initial state and one-step recurrence"
    audit.close("03", f"{run}: {check}", theta, expected)


def audit03(ev, a):
    s = ev.read(3, "summary.csv")
    t = ev.read(3, "trajectories.csv")
    g = ev.read(3, "gradient_checks.csv")
    h = ev.read(3, "hessian_checks.csv")
    p = ev.read(3, "predictions.csv")
    a.count("03", "runs", len(s), 7)
    a.count("03", "states", len(t), 1407)
    a.count("03", "gradient rows", len(g), 24)
    a.count("03", "Hessian rows", len(h), 72)
    groups = group_rows(t,"run")
    a.count("03", "unique runs", len(groups), 7)
    check_states(a,"03",groups,200,"update")
    for r in s:
        run = r["run"]
        states = groups[(run,)]
        design,y = log.dataset(r["geometry"])
        ridge, eta = float(r["ridge"]), float(r["rate"])
        theta = np.column_stack([col(states,k) for k in ("b","w1","w2")])
        upper, bound = log.smoothness(design, ridge)
        check_logistic_trajectory(a, run, design, y, theta, eta, ridge, bound)
        a.close("03", f"{run}: objective", col(states,"objective"),
                [log.objective(design,y,v,ridge) for v in theta])
        a.close("03", f"{run}: summary objective", [float(r["final_objective"])], [float(states[-1]["objective"])])
        vals = [v for v in p if v["run"] == run]
        a.count("03", f"{run}: prediction rows", len(vals),len(y))
        a.close("03", f"{run}: probability",col(vals,"probability"),log.probabilities(design,theta[-1]))
        a.close("03", f"{run}: labels",col(vals,"label"),y)
        a.close("03", f"{run}: accuracy", [float(r["accuracy"])],[np.mean((log.probabilities(design,theta[-1])>=.5)==y)])
        a.close("03", f"{run}: sufficient rate", [float(r["sufficient_rate_limit"])],[bound])
        if eta < bound:
            a.truth("03", f"{run}: guaranteed nonincrease", np.diff(col(states,"objective"))<=1e-10)
    a.close("03","gradient differences",col(g,"analytical"),col(g,"numerical"),atol=1e-7)
    a.close("03","Hessian differences",col(h,"analytical"),col(h,"numerical"),atol=1e-7)
    return s


def audit04(ev, a):
    s = ev.read(4, "summary.csv")
    t = ev.read(4, "trajectories.csv")
    g = ev.read(4, "gradient_checks.csv")
    f = ev.read(4, "forward_checks.csv")
    a.count("04","runs",len(s),7)
    a.count("04","states",len(t),3507)
    a.count("04","gradient rows",len(g),204)
    a.count("04","forward checks",len(f),12)
    groups=group_rows(t,"run")
    a.count("04","unique runs",len(groups),7)
    check_states(a,"04",groups,500,"epoch")
    for r in s:
        name=r["run"]
        states=groups[(name,)]
        x,y=nn.dataset(r["dataset"])
        params=np.column_stack([col(states,k) for k in nn.PARAMETER_NAMES])
        losses, predictions=[],[]
        for v in params:
            model=nn.Parameters.from_flat(v)
            output=nn.forward(x,model,r["activation"])
            losses.append(nn.loss(x,y,model,r["activation"]))
            predictions.append(np.mean(nn.prediction(output)==y))
        a.close("04",f"{name}: replayed losses",col(states,"loss"),losses)
        a.close("04",f"{name}: replayed accuracy",col(states,"accuracy"),predictions)
        a.close("04",f"{name}: summary loss/accuracy",
                [float(r["final_loss"]),float(r["final_accuracy"])],[losses[-1],predictions[-1]])
        # Reexecute every transition from the recorded parameters.
        expected=[]
        for v in params[:-1]:
            model=nn.Parameters.from_flat(v)
            expected.append(nn.update(model,nn.gradients(x,y,model,r["activation"]),float(r["eta"])).flat())
        a.close("04",f"{name}: gradient updates",params[1:],expected)
    a.close("04","gradient differences",col(g,"analytical"),col(g,"numerical"),atol=1e-7)
    a.truth("04","forward check flags and tolerances",[flag(r["passed"]) and float(r["max_abs_error"])<=1e-12 for r in f])
    return s


def audit05(ev, a):
    s=ev.read(5,"audit_summary.csv")
    c=ev.read(5,"coordinate_checks.csv")
    d=ev.read(5,"directional_checks.csv")
    scalar=ev.read(5,"scalar_sweep.csv")
    descent=ev.read(5,"descent_validation.csv")
    a.count("05","audit rows",len(s),40)
    a.count("05","coordinate rows",len(c),344)
    a.count("05","direction rows",len(d),120)
    a.count("05","scalar rows",len(scalar),204)
    a.count("05","Taylor rows",len(descent),8)
    for name,rows in (("coordinates",c),("directions",d)):
        err=np.abs(col(rows,"analytical")-col(rows,"numerical"))
        a.close("05",f"{name}: absolute error",col(rows,"abs_error"),err)
        tol=1e-7+1e-5*np.maximum(np.abs(col(rows,"analytical")),np.abs(col(rows,"numerical")))
        a.close("05",f"{name}: mixed tolerance",col(rows,"tolerance"),tol)
        a.close("05",f"{name}: normalized ratio",col(rows,"ratio"),err/tol,atol=1e-6)
        a.truth("05",f"{name}: flag agreement",[flag(r["passed"])==(float(r["ratio"])<=1) for r in rows])
    groups=group_rows(c,"model","probe","fault")
    a.count("05","unique coordinate groups",len(groups),40)
    for r in s:
        key=tuple(r[k] for k in ("model","probe","fault"))
        rows=groups[key]
        a.count("05",f"{key}: coordinate count",len(rows),int(r["coordinates"]))
        fails=sum(not flag(v["passed"]) for v in rows)
        a.count("05",f"{key}: failed count",fails,int(r["failed_components"]))
        a.truth("05",f"{key}: audit flag",flag(r["passed"])==(fails==0))
    a.count("05","correct audits",sum(r["fault"]=="correct" for r in s),10)
    a.count("05","fault audits",sum(r["fault"]!="correct" for r in s),30)
    a.truth("05","correct accepted and injected faults detected",
            [flag(r["passed"])==(r["fault"]=="correct") for r in s])
    a.truth("05","direction detection",[flag(r["passed"])==(r["fault"]=="correct") for r in d])
    a.close("05","Taylor remainder",col(descent,"remainder"),col(descent,"actual_change")-col(descent,"predicted_change"))
    a.truth("05","local descent/ascent signs",[(float(r["actual_change"])<0)==(r["direction"]=="descent") for r in descent])
    return s,descent


def audit06(ev,a):
    matrices=ev.read(6,"matrix_rank_sweep.csv")
    spectrum=ev.read(6,"singular_values.csv")
    pca=ev.read(6,"pca_summary.csv")
    components=ev.read(6,"pca_components.csv")
    verification=ev.read(6,"verification.csv")
    a.count("06","matrix rank rows",len(matrices),20)
    a.count("06","PCA rank rows",len(pca),12)
    a.count("06","original verification rows",len(verification),115)
    a.truth("06","original verification tolerance",
            [flag(r["passed"]) and abs(float(r["absolute_error"]))<=float(r["tolerance"]) for r in verification])
    for key, rows in group_rows(spectrum,"case").items():
        name=key[0]
        values=col(rows,"singular_value")
        a.truth("06",f"{name}: descending singular values",np.diff(values)<=1e-10)
        for r in [v for v in matrices if v["case"]==name]:
            k=int(r["rank"])
            expected=np.linalg.norm(values[k:])
            a.close("06",f"{name}/{k}: SVD tails",[float(r["frobenius_error"]),float(r["spectral_error"])],
                    [expected,values[k] if k<len(values) else 0])
            a.close("06",f"{name}/{k}: retained energy",
                    [float(r["retained_energy"])],[np.sum(values[:k]**2)/np.sum(values**2)])
            a.truth("06",f"{name}/{k}: optimal vs column baseline",
                    float(r["frobenius_error"])<=float(r["baseline_error"])+ATOL)
    for key,rows in group_rows(components,"case").items():
        variance=col(rows,"variance")
        for r in [v for v in pca if v["case"]==key[0]]:
            k=int(r["rank"])
            a.close("06",f"{key[0]}/{k}: PCA cumulative variance and tail",
                    [float(r["explained_ratio"]),float(r["transformed_error"])],
                    [variance[:k].sum()/variance.sum(), np.sqrt(7*variance[k:].sum())])
    return matrices,pca


def spectral_bridge(audit):
    """Experiment 02 design spectra linked to Experiment 01 stability and 06 SVD."""
    rows=[]
    for geometry,representation in lr.CASES:
        x,y=lr.dataset(geometry)
        z=lr.fit_transform(x,representation).apply(x)
        design=lr.design_matrix(z)
        _,s,_=svd.thin_svd(design)
        eigen=np.sort(2*s*s/len(y))
        kappa=eigen[-1]/eigen[0]
        eta=2/(eigen[-1]+eigen[0])
        rho=(kappa-1)/(kappa+1)
        audit.close("bridge",f"{geometry}/{representation}: Hessian spectrum",
                    np.linalg.eigvalsh(lr.hessian(design)),eigen)
        audit.close("bridge",f"{geometry}/{representation}: minimax contraction",
                    [np.max(np.abs(1-eta*eigen))],[rho])
        # Same zero initialization, same data, same 120 updates; representation changes.
        theta=lr.descent(design,y,eta,120)
        loss=np.array([lr.loss(design,y,v) for v in theta])
        initial=loss[0]
        bound=rho**240
        audit.truth("bridge",f"{geometry}/{representation}: quadratic loss upper bound",
                    loss[-1]/initial<=bound+1e-12)
        rows.append(dict(geometry=geometry,representation=representation,sigma_max=s[0],sigma_min=s[-1],
                         lambda_min=eigen[0],lambda_max=eigen[-1],condition_number=kappa,
                         eta_optimal=eta,spectral_radius=rho,final_loss_ratio=loss[-1]/initial,
                         worst_case_loss_ratio=bound,updates=120))
    return rows


def curvature_bridge(audit):
    """Compare MSE and unregularized BCE on precisely the same design."""
    x,_=log.dataset("overlap")
    mse=lr.hessian(x)
    vals=np.linalg.eigvalsh(mse)
    rows=[]
    for scale in (0.,1.,2.,5.,10.):
        theta=scale*log.TRUE_THETA
        h=log.hessian(x,theta)
        eig=np.linalg.eigvalsh(h)
        upper=log.smoothness(x)[0]
        audit.truth("bridge",f"curvature scale {scale}: PSD and global bound",
                    eig[0]>=-ATOL and eig[-1]<=upper+ATOL)
        if scale==0:
            audit.close("bridge","MSE vs BCE at zero: matrix factor eight",mse,8*h)
        rows.append(dict(scale=scale,mse_lambda_max=vals[-1],bce_lambda_min=eig[0],
                         bce_lambda_max=eig[-1],bce_global_upper=upper,
                         mse_strict_limit=2/vals[-1],bce_sufficient_limit=2/upper))
    return rows


def rank_prediction_bridge(audit):
    """Same Exp02 orthogonal features; compare input variance and target fit."""
    x,y=lr.dataset("orthogonal")
    z=x-x.mean(axis=0)
    u,s,vt=svd.thin_svd(z)
    energy=np.sum(s*s)
    # fixed low-variance feature, no target-dependent basis selection
    rare=x[:,2]*10
    rows=[]
    for name,target in (("original",y),("low_variance_target",rare)):
        centered=target-target.mean()
        baseline=np.mean(centered**2)
        for k in range(4):
            scores=z@vt[:k].T
            coef=np.linalg.lstsq(scores,centered,rcond=None)[0] if k else np.empty(0)
            prediction=scores@coef+target.mean()
            residual=prediction-target
            mse=float(np.mean(residual**2))
            projected=u[:,:k]@(u[:,:k].T@centered)
            audit.close("bridge",f"{name}/{k}: score solver vs orthogonal projection",
                        prediction,projected+target.mean())
            rows.append(dict(target=name,rank=k,explained_input_variance=np.sum(s[:k]**2)/energy,
                             target_mse=mse,baseline_mse=baseline,target_r2=1-mse/baseline,
                             input_residual=np.linalg.norm(s[k:])))
    rare2=[r for r in rows if r["target"]=="low_variance_target" and r["rank"]==2][0]
    audit.truth("bridge","high input variance and no low-variance target fit",
                rare2["explained_input_variance"]>.999 and abs(rare2["target_r2"])<ATOL)
    return rows


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_report(source_root,source_layout,output):
    """Never mutate earlier results; fail if evidence is missing or inconsistent."""
    pts=Path(output)
    for root in (Path(source_root), ROOT/"experiments"):
        for name in NAMES:
            source=(root/name).resolve()
            if pts.resolve()==source or source in pts.resolve().parents:
                raise ValueError("Output cannot be inside a source experiment directory")
    ev=Evidence(source_root,source_layout)
    a=Audit()
    s1=audit01(ev,a)
    s2,geo=audit02(ev,a)
    s3=audit03(ev,a)
    s4=audit04(ev,a)
    s5,descent=audit05(ev,a)
    matrices,pca=audit06(ev,a)
    spectral=spectral_bridge(a)
    curvature=curvature_bridge(a)
    rank=rank_prediction_bridge(a)
    # Explicitly non-comparable metric types stay in separate named series.
    studies=[
        dict(study="01",topic="Gradient descent",runs=len(s1),states=427,derivative_rows=4,metric="final MSE",caution="Exact boundary for this quadratic only"),
        dict(study="02",topic="Multivariable regression",runs=len(s2),states=968,derivative_rows=40,metric="final MSE",caution="Compare representations within a fixed geometry"),
        dict(study="03",topic="Logistic regression",runs=len(s3),states=1407,derivative_rows=24+72,metric="penalized objective",caution="Sufficient bound, not exact boundary"),
        dict(study="04",topic="Backpropagation",runs=len(s4),states=3507,derivative_rows=204,metric="BCE / training accuracy",caution="Synthetic training cases, no generalization"),
        dict(study="05",topic="Gradient checking",runs=None,states=None,derivative_rows=344+120,metric="tolerance ratio",caution="Injected faults at chosen probes only"),
        dict(study="06",topic="SVD and PCA",runs=None,states=None,derivative_rows=None,metric="rank residual / explained variance",caution="Input variance is not task accuracy"),
    ]
    pts.mkdir(parents=True,exist_ok=True)
    result={"study_inventory":studies,"spectral_bridge":spectral,"curvature_bridge":curvature,
            "rank_prediction_bridge":rank,"audit_checks":a.rows,"source_manifest":ev.manifest}
    for name,rows in result.items():
        write_csv(pts/f"{name}.csv",rows)
    counts=Counter(r["study"] for r in a.rows)
    metadata=dict(source_layout=source_layout,source_files=len(ev.manifest),audit_groups=len(a.rows),
                  passed_groups=sum(r["passed"] for r in a.rows),
                  scalar_or_boolean_comparisons=sum(r["comparisons"] for r in a.rows),
                  group_counts=dict(counts),spectral_rows=len(spectral),curvature_rows=len(curvature),
                  rank_prediction_rows=len(rank),numpy=np.__version__)
    (pts/"run_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    payload=dict(metadata=metadata,studies=studies,spectral=spectral,curvature=curvature,rank=rank,
                 gd=s1,logistic=s3,network=s4,audits=s5,image=[r for r in matrices if r["case"]=="image"],pca=pca)
    (pts/"dashboard_data.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if not all(r["passed"] for r in a.rows):
        failures=[f"{r['study']}/{r['check']}" for r in a.rows if not r["passed"]]
        raise AssertionError("Evidence checks failed: "+", ".join(failures))
    return metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root",type=Path,default=ROOT/"experiments")
    p.add_argument("--source-layout",choices=LAYOUTS,default="reference")
    p.add_argument("--output-dir",type=Path,default=ROOT/"local_runs/exp07_comparative_research_report/verification")
    args=p.parse_args()
    m=build_report(args.source_root,args.source_layout,args.output_dir)
    print(f"Audited {m['source_files']} source CSVs: {m['passed_groups']}/{m['audit_groups']} groups passed ({m['scalar_or_boolean_comparisons']} scalar/Boolean comparisons).")
    print(f"New bridge observations: {m['spectral_rows']} spectral, {m['curvature_rows']} curvature, {m['rank_prediction_rows']} rank-prediction.")
    print("Cross-study evidence audit and mathematical bridge checks: PASS")
    print(f"Evidence: {args.output_dir.resolve()}")


if __name__=="__main__":
    main()
