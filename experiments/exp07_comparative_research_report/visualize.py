"""Render four comparative figures and optionally export a static dashboard snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .comparative_research_report import ROOT

COLORS=["#137582","#c77c32","#7764a3","#4267a7","#9f5064"]


def render(evidence, output, dashboard_js=None):
    data=json.loads((Path(evidence)/"dashboard_data.json").read_text(encoding="utf-8"))
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.grid":True,"grid.alpha":.22})

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(output/f"{name}.png",dpi=175,bbox_inches="tight",facecolor="white")
        plt.close(fig)

    rows=data["spectral"]
    labels=[r["geometry"][0].upper()+": "+r["representation"] for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.6))
    ax[0].barh(labels,[r["condition_number"] for r in rows],color=COLORS)
    ax[0].set(xscale="log",xlabel="Hessian condition number (log scale)",title="Same geometry, different coordinates")
    ax[0].invert_yaxis()
    x=np.arange(len(rows))
    # Near-zero values are shown using a floor only for the log chart.
    floor=1e-16
    measured=np.array([r["final_loss_ratio"] for r in rows])
    bound=np.array([r["worst_case_loss_ratio"] for r in rows])
    ax[1].scatter(x,np.maximum(measured,floor),s=58,color=COLORS[0],label="Measured loss ratio")
    ax[1].scatter(x,np.maximum(bound,floor),s=72,marker="x",color="#c77c32",label="Worst-case bound")
    ax[1].set(yscale="log",xticks=x,xticklabels=labels,ylabel="Final / initial MSE",title="After 120 updates at minimax rate")
    ax[1].tick_params(axis="x",rotation=29)
    ax[1].legend(fontsize=9);ax[1].axhline(floor,ls=":",color="#888")
    ax[1].text(.04,.07,"Values below 10⁻¹⁶\nshown at display floor",transform=ax[1].transAxes,fontsize=8)
    save(fig,"spectral_conditioning")

    c=data["curvature"]
    scale=[r["scale"] for r in c]
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.2))
    ax[0].plot(scale,[r["mse_lambda_max"] for r in c],"o-",label="MSE max eigenvalue",color=COLORS[1])
    ax[0].plot(scale,[r["bce_lambda_max"] for r in c],"s-",label="BCE max eigenvalue",color=COLORS[0])
    ax[0].axhline(c[0]["bce_global_upper"],ls="--",color="#666",label="BCE global upper bound")
    ax[0].set(xlabel="Multiple of known logistic optimum",ylabel="Largest Hessian eigenvalue",title="Same design: loss-dependent curvature")
    ax[0].legend(fontsize=8.5)
    ax[1].semilogy(scale,[r["bce_lambda_min"] for r in c],"o-",label="Smallest",color=COLORS[2])
    ax[1].semilogy(scale,[r["bce_lambda_max"] for r in c],"s-",label="Largest",color=COLORS[0])
    ax[1].set(xlabel="Multiple of known logistic optimum",ylabel="BCE Hessian eigenvalue (log scale)",title="Curvature changes with parameters")
    ax[1].legend()
    save(fig,"shared_design_curvature")

    r=data["rank"]
    original=[v for v in r if v["target"]=="original"]
    low=[v for v in r if v["target"]=="low_variance_target"]
    rank=[v["rank"] for v in original]
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.2))
    ax[0].plot(rank,[100*v["explained_input_variance"] for v in original],"o-",color=COLORS[0],label="Input variance")
    ax[0].plot(rank,[100*v["target_r2"] for v in original],"s--",color=COLORS[1],label="Original target R²")
    ax[0].plot(rank,[100*v["target_r2"] for v in low],"^--",color=COLORS[2],label="Low-variance target R²")
    ax[0].set(xlabel="Retained components",ylabel="Percentage",title="Variance is not predictive relevance",xticks=rank,ylim=(-5,105))
    ax[0].legend(fontsize=8.5)
    ax[1].plot(rank,[v["target_mse"]/v["baseline_mse"] for v in original],"s-",color=COLORS[1],label="Original target")
    ax[1].plot(rank,[v["target_mse"]/v["baseline_mse"] for v in low],"^-",color=COLORS[2],label="Low-variance target")
    ax[1].set(xlabel="Retained components",ylabel="MSE / mean-only baseline MSE",title="Same features, different targets",xticks=rank)
    ax[1].legend()
    save(fig,"variance_vs_prediction")

    fig,ax=plt.subplots(1,2,figsize=(11.6,4.5))
    gd=data["gd"]; rates=[float(v["learning_rate"]) for v in gd]
    labels=[f"{eta:g}" for eta in rates]
    gd_ratio=np.asarray([float(v["final_loss"])/float(v["initial_loss"]) for v in gd])
    ax[0].bar(labels,np.log10(np.maximum(gd_ratio,1e-32)),color=[COLORS[0] if eta<.5 else COLORS[1] for eta in rates])
    ax[0].axhline(0,color="#555",ls="--")
    ax[0].set(xlabel="Learning rate (Experiment 01)",ylabel="log₁₀(final / initial MSE)",title="Exact quadratic boundary at η = 0.5")
    a=data["audits"]
    keys=["correct","sign_flip","scale_mismatch","zero_component"]
    counts=[sum(v["fault"]==k and v["passed"]=="True" for v in a) for k in keys]
    rejected=[sum(v["fault"]==k and v["passed"]=="False" for v in a) for k in keys]
    ax[1].bar(keys,counts,color=COLORS[0],label="Accepted")
    ax[1].bar(keys,rejected,bottom=counts,color=COLORS[1],label="Rejected")
    ax[1].set(ylabel="Audits at selected probes",title="Gradient audit outcomes (Experiment 05)")
    ax[1].tick_params(axis="x",rotation=25);ax[1].legend()
    save(fig,"stability_and_gradient_audits")

    if dashboard_js is not None:
        target=Path(dashboard_js)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text("/* Generated from Experiment 07 evidence; do not hand-edit. */\n"
                          "globalThis.RESEARCH_DATA = "+json.dumps(data,allow_nan=False,separators=(",",":"))+";\n",
                          encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--dashboard-js",type=Path,help="Optional JS snapshot; omit to leave committed lab unchanged")
    args=parser.parse_args()
    render(args.evidence_dir,args.output_dir,args.dashboard_js)
    print("Generated four cross-study figures.")


if __name__=="__main__":
    main()
