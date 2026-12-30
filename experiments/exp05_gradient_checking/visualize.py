"""Generate four figures from Experiment 05 recorded evidence; no recomputation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import gradient_checking as g

COLORS = ["#087f78", "#3f78b5", "#b87823", "#a44658", "#6d6294"]
SHORT = ["01 · MSE", "02 · correlated MSE", "03 · ridge logistic",
         "04 · XOR tanh", "04 · linear sigmoid"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def scalar_plot(evidence, out):
    rows=read(evidence/"scalar_sweep.csv")
    fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
    for i,f in enumerate(g.SCALAR_FUNCTIONS):
        for j,p in enumerate(g.PRECISIONS):
            ax=axes[i,j]
            floor=1e-17 if p=="float64" else 1e-9
            for method,color in zip(g.SCALAR_METHODS,COLORS):
                r=[r for r in rows if (r["function"],r["precision"],r["method"])==(f,p,method)
                   and r["valid"]=="True"]
                h=[float(v["h"]) for v in r]
                err=[float(v["abs_error"]) for v in r]
                ax.loglog(h,[max(floor,e) for e in err],color=color,lw=1.8,marker="o",ms=3,label=method)
                zero_h=[a for a,b in zip(h,err) if b==0]
                if zero_h:
                    ax.scatter(zero_h,[floor]*len(zero_h),marker="v",color=color,s=35,zorder=4)
            ax.set(title=f"{f.capitalize()} · {p}",xlabel="Nominal step h",ylabel="Absolute error")
            ax.invert_xaxis()
            ax.legend(fontsize=8)
    fig.suptitle("Finite-difference error versus step size\nCollapsed perturbations omitted; exact zero shown at a visual floor (triangle)")
    save(fig,out/"scalar_error_sweep.png")


def model_plot(evidence,out):
    rows=read(evidence/"model_step_sweep.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained",sharey=True)
    models=list(dict.fromkeys(r["model"] for r in rows))
    for probe,ax in enumerate(axes):
        for model,label,color in zip(models,SHORT,COLORS):
            r=[r for r in rows if r["model"]==model and int(r["probe"])==probe]
            ax.loglog([float(v["h"]) for v in r],[max(1e-17,float(v["max_tolerance_ratio"])) for v in r],
                      label=label,color=color,marker="o",ms=4)
        ax.axhline(1,color="#b34144",ls="--",label="Pass threshold")
        ax.axvline(g.AUDIT_H,color="#718292",ls=":",label="Audit step")
        ax.invert_xaxis()
        ax.set(title=f"Probe {probe}",xlabel="Central difference step h",ylabel="Maximum error / tolerance")
    axes[0].legend(fontsize=8)
    fig.suptitle("Step-size sensitivity across actual previous-study gradients (ratio ≤ 1 passes)")
    save(fig,out/"model_step_sensitivity.png")


def fault_plot(evidence,out):
    rows=read(evidence/"audit_summary.csv")
    models=list(dict.fromkeys(r["model"] for r in rows))
    table=np.array([[float(next(r["max_ratio"] for r in rows if r["model"]==model
          and int(r["probe"])==probe and r["fault"]==fault))
          for fault in g.FAULTS] for model in models for probe in (0,1)])
    fig,ax=plt.subplots(figsize=(9,6.4),layout="constrained")
    transformed=np.log10(np.maximum(table,1e-12))
    bound=max(1,float(np.max(np.abs(transformed))))
    im=ax.imshow(transformed,cmap="RdBu_r",vmin=-bound,vmax=bound,aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j,i,"PASS" if table[i,j]<=1 else "FAIL",ha="center",va="center",
                    color="white" if abs(transformed[i,j])>.55*bound else "#162c42",weight="bold")
    ax.set_xticks(range(4),["Correct","Sign flip","Scale mismatch","Zero component"])
    ax.set_yticks(range(10),[f"{label} · probe {p}" for label in SHORT for p in (0,1)])
    fig.colorbar(im,ax=ax,label="log₁₀(maximum error / tolerance)")
    ax.set_title("Gradient audit: 10 correct probes and 30 injected faults")
    save(fig,out/"fault_detection.png")


def descent_plot(evidence,out):
    rows=read(evidence/"descent_validation.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for direction,color in zip(("descent","ascent"),COLORS):
        r=[r for r in rows if r["direction"]==direction]
        h=[float(v["h"]) for v in r]
        change=[float(v["actual_change"]) for v in r]
        predicted=[float(v["predicted_change"]) for v in r]
        axes[0].plot(h,change,marker="o",color=color,label=f"{direction}: measured")
        axes[0].plot(h,predicted,ls="--",color=color,label=f"{direction}: first order")
        axes[1].loglog(h,[float(v["remainder"]) for v in r],marker="o",color=color,label=direction)
    h=np.array([1e-4,1e-3,1e-2,.1])
    axes[1].loglog(h,.1*h*h,color="#718292",ls=":",label="Reference: 0.1 h²")
    axes[0].axhline(0,color="#718292",lw=1)
    axes[0].set(xlabel="Step h",ylabel="Change in XOR loss",title="Measured and predicted change")
    axes[1].set(xlabel="Step h",ylabel="Absolute Taylor remainder",title="Second-order remainder")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("Local descent/ascent validation at Experiment 04 fixed tanh initialization")
    save(fig,out/"descent_validation.png")


def render(evidence, out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.22,"font.family":"DejaVu Sans"})
    scalar_plot(evidence,out)
    model_plot(evidence,out)
    fault_plot(evidence,out)
    descent_plot(evidence,out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir",type=Path,default=g.HERE/"results")
    parser.add_argument("--output-dir",type=Path,default=g.HERE/"results")
    args=parser.parse_args()
    render(args.evidence_dir,args.output_dir)
    print("Generated four evidence figures.")


if __name__=="__main__":
    main()
