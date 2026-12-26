"""Publication-ready plots generated directly from measured trajectories."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .18, "mathtext.fontset": "stix"})
COLORS = ["#155e75", "#d97706", "#64748b", "#7c3aed", "#059669"]


def plot_results(out: Path, summary, trajectory, geometries):
    def curve(row):
        return [t for t in trajectory if all(t[k]==row[k] for k in ("geometry","representation","rate"))]
    def label(row):
        return f"{row['geometry'].capitalize()} / {row['representation']}"
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out/name, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    opt = [r for r in summary if r["rate"]=="optimal"]
    fig, ax = plt.subplots(figsize=(10,5))
    for color,row in zip(COLORS,opt):
        rows=curve(row)
        ax.semilogy([r["update"] for r in rows], [max(r["loss"],1e-30) for r in rows],
                    label=label(row), color=color, linewidth=2)
    ax.axhline(1e-6,color="#94a3b8",linestyle="--",label=r"Target $10^{-6}$")
    ax.set(xlabel="Gradient updates", ylabel="MSE (log scale; floor $10^{-30}$)",
           title="Feature geometry changes convergence at the best constant rate")
    ax.legend(loc="best",fontsize=9)
    save(fig,"conditioning_comparison.png")

    fig, axes=plt.subplots(1,2,figsize=(11,4.5))
    for i,(color,row) in enumerate(zip(COLORS,geometries)):
        axes[0].scatter([i]*4,[row[f"lambda_{j+1}"] for j in range(4)],color=color,s=48)
    names=[label(r).replace(" / ","\n") for r in geometries]
    for ax in axes:
        ax.set_xticks(range(len(names)),names,rotation=15,ha="right",fontsize=9)
        ax.set_yscale("log")
    axes[0].set(ylabel=r"Eigenvalue of $H$",title="Hessian spectrum")
    axes[1].bar(range(len(names)),[r["condition_number"] for r in geometries],color=COLORS)
    axes[1].set(ylabel=r"Condition number $\kappa(H)$",title="Curvature imbalance")
    save(fig,"hessian_spectrum.png")

    fig,ax=plt.subplots(figsize=(9,4.8))
    for color,row in zip(["#16836b","#b7791f","#be123c"],
                          [r for r in summary if r["rate"]!="optimal"]):
        rows=curve(row)
        ax.semilogy([r["update"] for r in rows],[max(r["loss"],1e-30) for r in rows],
                    label=row["rate"].replace("_"," "),color=color,linewidth=2)
    ax.set(xlabel="Gradient updates",ylabel="MSE (log scale)",title="Crossing the exact stability boundary")
    ax.legend()
    save(fig,"stability_boundary.png")

    fig,axes=plt.subplots(1,3,figsize=(11,4),sharex=True)
    for j,ax in enumerate(axes,1):
        for color,row in zip(COLORS,opt):
            rows=curve(row)
            ax.plot([r["update"] for r in rows],[r[f"w{j}"] for r in rows],color=color,label=label(row))
        ax.axhline([2,-.8,5][j-1],color="#1f2937",linestyle="--",label="True coefficient")
        ax.set(title=f"Original coefficient $w_{j}$",xlabel="Updates")
    axes[0].set_ylabel("Coefficient")
    handles,labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=8)
    fig.subplots_adjust(bottom=.26)
    fig.savefig(out/"coefficient_recovery.png",dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)
