"""Controlled SVD, PCA and matrix compression experiments (NumPy, no ML library)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TOL = 1e-9
IMAGE_RANKS = (0, 1, 2, 4, 8, 16, 24, 32)


def matrix_case(spectrum=(6., 3., 1.)):
    """Non-axis-aligned matrix with a known singular spectrum."""
    u = np.array([[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]]) / 2
    v = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]])
    return (u * np.asarray(spectrum)) @ v.T


def pca_data():
    """Balanced 8-observation datasets with exact centered second moments."""
    signs = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1)
                      for c in (-1, 1)], dtype=float)
    v = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]])
    known = (signs * [4, 2, .5]) @ v.T + [10, -4, 2]
    a, b, c = signs.T
    scaled = np.column_stack([10*a, a+.5*b, .1*c]) + [20, 3, 1]
    return known, scaled


def synthetic_image():
    """32 × 40 bounded gray field: three smooth modes and deterministic texture."""
    i, j = np.meshgrid(np.arange(32), np.arange(40), indexing="ij")
    return (.45 + .18*np.sin(2*np.pi*i/32)*np.cos(2*np.pi*j/40)
            + .16*np.exp(-((i-15)/8)**2)*np.exp(-((j-19)/10)**2)
            + .09*np.cos(4*np.pi*i/32)*np.sin(4*np.pi*j/40)
            + .035*np.sin(.13*(i+1)*(j+1)))


def as_matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError("Expected a finite, nonempty 2-D matrix")
    return a


def thin_svd(a):
    """Stable LAPACK-backed thin SVD; algebra after decomposition is explicit."""
    return np.linalg.svd(as_matrix(a), full_matrices=False)


def truncate(u, s, vt, k):
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= len(s):
        raise ValueError("rank must be an integer between zero and min(shape)")
    return (u[:, :k] * s[:k]) @ vt[:k, :]


def rank_metrics(a, u, s, vt, k):
    approx = truncate(u, s, vt, k)
    error = a - approx
    energy = float(s @ s)
    tail = float(s[k:] @ s[k:])
    m, n = a.shape
    storage = k*(m+n+1)
    baseline = a.copy()
    baseline[:, k:] = 0   # A feasible rank <= k comparator, not an optimized baseline.
    return dict(rank=k, frobenius_error=float(np.linalg.norm(error)),
                theoretical_error=float(np.sqrt(tail)),
                spectral_error=float(np.linalg.norm(error, ord=2)),
                theoretical_spectral=float(s[k]) if k < len(s) else 0.,
                retained_energy=float(s[:k] @ s[:k] / energy) if energy else None,
                rmse=float(np.sqrt(np.mean(error**2))),
                baseline_error=float(np.linalg.norm(a-baseline)),
                factor_values=storage, dense_values=m*n,
                compression_ratio=m*n/storage if storage else None)


def fit_pca(x, standardize=False):
    """Fit mean, optional population standard deviations and sample PCA."""
    x = as_matrix(x)
    if len(x) < 2:
        raise ValueError("PCA needs at least two observations")
    mean = x.mean(axis=0)
    scale = x.std(axis=0) if standardize else np.ones(x.shape[1])
    if np.any(scale == 0):
        raise ValueError("Cannot standardize a constant feature")
    z = (x-mean)/scale
    u, s, vt = thin_svd(z)
    variances = s**2/(len(x)-1)
    total = variances.sum()
    return dict(mean=mean, scale=scale, z=z, u=u, s=s, vt=vt,
                variance=variances, ratio=variances/total if total else np.zeros_like(s))


def transform(x, model, k):
    x = as_matrix(x)
    if x.shape[1] != len(model["mean"]):
        raise ValueError("Feature count differs from fitted PCA")
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= len(model["s"]):
        raise ValueError("Invalid component count")
    return ((x-model["mean"])/model["scale"]) @ model["vt"][:k].T


def inverse_transform(scores, model):
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 2 or scores.shape[1] > len(model["s"])
            or not np.isfinite(scores).all()):
        raise ValueError("Invalid score matrix")
    return (scores @ model["vt"][:scores.shape[1]])*model["scale"] + model["mean"]


def covariance_reference(z):
    """Independent symmetric eigenvalue reference."""
    vals, vecs = np.linalg.eigh(z.T @ z/(len(z)-1))
    return vals[::-1], vecs[:, ::-1]


def verify_matrix(a, u, s, vt):
    q = len(s)
    gram = a @ a.T if a.shape[0] <= a.shape[1] else a.T @ a
    eig = np.linalg.eigvalsh(gram)[::-1]
    return {
        "factor_reconstruction": np.linalg.norm(a-truncate(u,s,vt,q)),
        "left_orthogonality": np.linalg.norm(u.T@u-np.eye(q)),
        "right_orthogonality": np.linalg.norm(vt@vt.T-np.eye(q)),
        "gram_eigenvalues": np.max(np.abs(eig-s**2)),
        "frobenius_energy": abs(np.sum(a*a)-s@s),
    }


def verify_pca(x, model):
    z, s, vt = (model[key] for key in ("z", "s", "vt"))
    vals, vecs = covariance_reference(z)
    q = len(s)
    t = transform(x, model, q)
    cov = z.T @ z/(len(z)-1)
    # Compare covariance reconstructed from modes, not arbitrary signs/bases.
    return {
        "centered_mean": np.max(np.abs(z.mean(axis=0))),
        "covariance_eigenvalues": np.max(np.abs(vals[:q]-model["variance"])),
        "covariance_reconstruction": np.linalg.norm(cov-(vt.T*model["variance"])@vt),
        "score_covariance": np.linalg.norm(t.T@t/(len(z)-1)-np.diag(model["variance"])),
        "inverse_full": np.linalg.norm(x-inverse_transform(t, model)),
        "eigh_covariance": np.linalg.norm(cov-(vecs*vals)@vecs.T),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    matrices = {"known": matrix_case(), "rank_deficient": matrix_case((6,3,0)),
                "repeated": matrix_case((6,3,3)), "image": synthetic_image()}
    sweep, spectrum, checks = [], [], []

    def check(case, name, error):
        error = float(abs(error))
        checks.append(dict(case=case, check=name, absolute_error=error,
                           tolerance=TOL, passed=bool(error <= TOL)))

    for name, a in matrices.items():
        u, s, vt = thin_svd(a)
        for key, error in verify_matrix(a,u,s,vt).items():
            check(name,key,error)
        if name != "image":
            expected = {"known": [6,3,1], "rank_deficient": [6,3,0],
                        "repeated": [6,3,3]}[name]
            check(name,"known_spectrum",np.max(np.abs(s-expected)))
        for j, value in enumerate(s,1):
            spectrum.append(dict(case=name, component=j, singular_value=value))
        ranks = IMAGE_RANKS if name=="image" else range(len(s)+1)
        for k in ranks:
            row = rank_metrics(a,u,s,vt,k)
            sweep.append(dict(case=name, **row))
            check(name,f"rank_{k}_frobenius",row["frobenius_error"]-row["theoretical_error"])
            check(name,f"rank_{k}_spectral",row["spectral_error"]-row["theoretical_spectral"])
            check(name,f"rank_{k}_baseline",max(0,row["frobenius_error"]-row["baseline_error"]))
    known, scaled = pca_data()
    cases = {"known_raw": (known,False), "scaled_raw": (scaled,False),
             "scaled_standardized": (scaled,True)}
    psummary, components, scores, data = [], [], [], []
    for name,(x,standardize) in cases.items():
        model = fit_pca(x,standardize)
        for key,error in verify_pca(x,model).items():
            check(name,key,error)
        if name=="known_raw":
            check(name,"known_variance",np.max(np.abs(model["variance"]-8*np.array([16,4,.25])/7)))
        t = transform(x,model,3)
        for j in range(3):
            components.append(dict(case=name,component=j+1,variance=model["variance"][j],
                                   explained_ratio=model["ratio"][j],loading_1=model["vt"][j,0],
                                   loading_2=model["vt"][j,1],loading_3=model["vt"][j,2]))
        for i,(row,score) in enumerate(zip(x,t),1):
            scores.append(dict(case=name,observation=i,pc1=score[0],pc2=score[1],pc3=score[2]))
            data.append(dict(case=name,observation=i,x1=row[0],x2=row[1],x3=row[2]))
        for k in range(4):
            rec = inverse_transform(transform(x,model,k),model)
            zerr = np.linalg.norm((x-rec)/model["scale"])
            tail = np.linalg.norm(model["s"][k:])
            psummary.append(dict(case=name,rank=k,explained_ratio=float(model["ratio"][:k].sum()),
                                 transformed_error=zerr,theoretical_error=tail,
                                 original_rmse=np.sqrt(np.mean((x-rec)**2))))
            check(name,f"rank_{k}_tail",zerr-tail)
    # Hold out observations that were not used to fit preprocessing or PCA.
    holdout = np.array([[24.,3.4,1.07],[13.,2.3,.91]])
    fitted = fit_pca(scaled,True)
    holdout_rec = inverse_transform(transform(holdout,fitted,2),fitted)
    check("heldout","full_inverse",np.linalg.norm(holdout-inverse_transform(transform(holdout,fitted,3),fitted)))
    held = [dict(observation=i+1,x1=x[0],x2=x[1],x3=x[2],recon1=r[0],recon2=r[1],recon3=r[2])
            for i,(x,r) in enumerate(zip(holdout,holdout_rec))]
    for filename,rows in [("matrix_rank_sweep",sweep),("singular_values",spectrum),
                          ("pca_summary",psummary),("pca_components",components),
                          ("pca_scores",scores),("pca_data",data),("heldout_reconstruction",held),
                          ("verification",checks)]:
        write_csv(output/f"{filename}.csv",rows)
    zero = np.zeros((3,2))
    u,s,vt = thin_svd(zero)
    zero_energy_undefined = rank_metrics(zero,u,s,vt,0)["retained_energy"] is None
    try:
        fit_pca(np.ones((3,2)),True)
    except ValueError:
        constant_rejected = True
    else:
        constant_rejected = False
    edges = dict(zero_matrix_energy_undefined=zero_energy_undefined,
                 constant_standardization_rejected=constant_rejected,
                 repeated_singular_values_basis_not_unique=True,
                 rank_zero_storage_ratio_undefined=True,
                 heldout_uses_training_fit=True)
    (output/"edge_cases.json").write_text(json.dumps(edges,indent=2)+"\n")
    metadata = dict(matrix_cases=list(matrices),pca_cases=list(cases),image_shape=[32,40],
                    matrix_rank_rows=len(sweep),pca_rank_rows=len(psummary),checks=len(checks),
                    checks_passed=sum(r["passed"] for r in checks),absolute_tolerance=TOL,
                    numpy_version=np.__version__,deterministic=True)
    (output/"run_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    if not all(r["passed"] for r in checks) or not (zero_energy_undefined and constant_rejected):
        raise AssertionError("Numerical verification failed; inspect verification.csv")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("local_runs/exp06_svd_and_dimensionality_reduction/verification"))
    args=parser.parse_args()
    result=run(args.output_dir)
    print(f"Completed {result['matrix_rank_rows']} matrix ranks, {result['pca_rank_rows']} PCA ranks and {result['checks']} numerical checks.")
    print("SVD reconstruction, optimal rank errors and PCA covariance checks: PASS")
    print(f"Evidence: {args.output_dir.resolve()}")


if __name__=="__main__":
    main()
