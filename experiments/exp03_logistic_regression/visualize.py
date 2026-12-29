"""Measured figures; no training logic."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":.2,"mathtext.fontset":"stix"})
COLORS=["#1b6a83","#0b9378","#d18a28","#bb3451","#7357ad"]
LABELS={"overlap_slow":"η=0.1","overlap_base":"η=1","overlap_safe":"η=6",
        "overlap_aggressive":"η=20","overlap_ridge":"η=1, ridge λ=0.1",
        "separable_unregularized":"Unregularized","separable_ridge":"Ridge λ=0.1"}


def plot_results(out:Path,summary,trajectory,data,refs):
    from .logistic_regression import sigmoid
    def rows(name): return [r for r in trajectory if r["run"]==name]
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(out/name,dpi=170,bbox_inches="tight",facecolor="white")
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for c,name in zip(COLORS,list(LABELS)[:4]):
        r=rows(name)
        axes[0].plot([s["update"] for s in r],[s["objective"] for s in r],color=c,label=LABELS[name],lw=1.7)
        axes[1].plot([s["update"] for s in r[:21]],[s["objective"] for s in r[:21]],color=c,label=LABELS[name],lw=1.7)
    for ax,title in zip(axes,["All recorded updates","First 20 updates (detail)"]):
        ax.set(xlabel="Gradient updates",ylabel="Mean binary cross-entropy",title=title)
        ax.legend(fontsize=9)
    save(fig,"learning_rate_comparison.png")

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
    for c,name in zip([COLORS[0],COLORS[4]],["separable_unregularized","separable_ridge"]):
        r=rows(name)
        for ax,key in zip(axes,["bce","weight_norm"]):
            ax.plot([s["update"] for s in r],[s[key] for s in r],color=c,lw=2,label=LABELS[name])
    axes[0].set(xlabel="Gradient updates",ylabel="Unpenalized BCE",title="Separable data: training loss")
    axes[1].set(xlabel="Gradient updates",ylabel="Weight norm",title="Separable data: coefficient growth")
    for ax in axes: ax.legend()
    save(fig,"separation_regularization.png")

    fig,axes=plt.subplots(1,2,figsize=(10,4.6),sharex=True,sharey=True)
    grid=np.linspace(-1.5,1.5,160); xx,yy=np.meshgrid(grid,grid)
    for ax,name,geometry in zip(axes,["overlap_safe","separable_ridge"],["overlap","separable"]):
        row=next(r for r in summary if r["run"]==name)
        zz=row["b"]+row["w1"]*xx+row["w2"]*yy
        im=ax.contourf(xx,yy,sigmoid(zz),levels=np.linspace(0,1,21),cmap="RdBu_r",vmin=0,vmax=1)
        ax.contour(xx,yy,zz,levels=[0],colors="#142b42",linewidths=1.8)
        a,y=data[geometry]
        for x1,x2 in np.unique(a[:,1:],axis=0):
            keep=(a[:,1]==x1)&(a[:,2]==x2)
            n=int(keep.sum()); k=int(y[keep].sum())
            ax.scatter(x1,x2,s=85,c="white",edgecolors="#142b42",zorder=3)
            ax.annotate(f"{k}/{n} positive",(x1,x2),xytext=(0,12),textcoords="offset points",
                        ha="center",fontsize=9,color="#142b42",
                        bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=2))
        ax.set(xlabel="Feature 1",title="Overlapping labels" if geometry=="overlap" else "Separable + ridge",
               xlim=(-1.5,1.5),ylim=(-1.5,1.5),aspect="equal")
    axes[0].set_ylabel("Feature 2")
    fig.subplots_adjust(right=.88,wspace=.12,bottom=.13,top=.89)
    bar=fig.colorbar(im,ax=axes,shrink=.8,pad=.03)
    bar.set_label("Predicted probability")
    fig.savefig(out/"decision_boundaries.png",dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    for c,name in zip(COLORS,list(LABELS)[:4]):
        r=rows(name)
        axes[0].semilogy([s["update"] for s in r],[max(float(s["reference_gap"]),1e-16) for s in r],
                        lw=1.8,color=c,label=LABELS[name])
        axes[1].semilogy([s["update"] for s in r],[max(s["grad_norm"],1e-16) for s in r],
                        lw=1.8,color=c,label=LABELS[name])
    axes[0].set(xlabel="Gradient updates",ylabel="Objective minus reference (log)",title="Reference optimality gap")
    axes[1].set(xlabel="Gradient updates",ylabel="Gradient norm (log)",title="Stationarity check")
    for ax in axes: ax.legend(fontsize=9)
    save(fig,"optimality_verification.png")
