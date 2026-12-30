"""Render four figures from recorded reference CSV data; no retraining."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import neural_network_backpropagation as m

COLORS = ["#007a78", "#4785be", "#b27825", "#7d768e", "#b14b4b", "#5b9250", "#344b62"]
LABELS = ["XOR · tanh", "XOR · tanh, slow", "XOR · sigmoid", "XOR · identity",
          "XOR · zero", "XOR · saturated", "Linear · identity"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render(evidence, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = read(evidence/"trajectories.csv")
    groups = [[r for r in rows if r["run"] == name] for name,*_ in m.RUNS]
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.22,"font.family":"DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(9,5),layout="constrained")
    for g,label,color in zip(groups,LABELS,COLORS):
        ax.semilogy([int(r["epoch"]) for r in g],[float(r["loss"]) for r in g],label=label,color=color,lw=2)
    ax.axhline(np.log(2),ls=":",color="gray",label="ln(2)")
    ax.set(xlabel="Full-batch updates",ylabel="Mean binary cross-entropy",title="Learning curves: nonlinear capacity versus linear controls")
    ax.legend(ncol=2,fontsize=9); save(fig,output/"learning_curves.png")
    fig, axes = plt.subplots(2,3,figsize=(10,6.4),layout="constrained")
    grid=np.linspace(-1.6,1.6,150); xx,yy=np.meshgrid(grid,grid)
    for ax,i in zip(axes.flat,[0,1,2,3,4,6]):
        name,data,kind,*_=m.RUNS[i]
        t=m.Parameters.from_flat([float(groups[i][-1][k]) for k in m.PARAMETER_NAMES])
        p=m.forward(np.c_[xx.ravel(),yy.ravel()],t,kind).p.reshape(xx.shape)
        # A nearly constant probability surface has no meaningful 0.5 contour;
        # do not draw roundoff-level contour artifacts.
        if np.max(np.abs(p-.5)) < 1e-10:
            p = np.full_like(p,.5)
        im=ax.contourf(xx,yy,p,levels=np.linspace(0,1,21),cmap="RdBu",vmin=0,vmax=1)
        if p.min()<.5<p.max():
            ax.contour(xx,yy,p,levels=[.5],colors="#243746",linewidths=1.2)
        x,y=m.dataset(data)
        ax.scatter(x[:,0],x[:,1],c=y.ravel(),cmap="RdBu",vmin=0,vmax=1,edgecolors="black",s=52)
        ax.set(title=LABELS[i],xlabel="Input x₁",ylabel="Input x₂",aspect="equal")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Predicted probability P(y = 1)",shrink=.8)
    fig.suptitle("Learned probability surfaces (only four training points per run)")
    save(fig,output/"decision_boundaries.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for i in [0,2,4,5]:
        g=groups[i]; ep=[int(r["epoch"]) for r in g]
        for ax,key,lab in zip(axes,["hidden_grad_norm","output_grad_norm"],["Hidden-layer gradient norm","Output-layer gradient norm"]):
            ax.plot(ep,[float(r[key]) for r in g],color=COLORS[i],label=LABELS[i],lw=1.8)
            ax.set_yscale("symlog",linthresh=1e-6)
            ax.set(xlabel="Updates",ylabel=lab)
    axes[0].legend(fontsize=8); fig.suptitle("Gradient flow (symmetric log scale preserves zero)")
    save(fig,output/"gradient_flow.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    z=np.linspace(-8,8,401)
    for kind,c in zip(m.ACTIVATIONS,COLORS):
        axes[0].plot(z,m.activation_derivative(z,kind),label=kind,color=c,lw=2)
    axes[0].set(title="Activation derivatives",xlabel="Preactivation",ylabel="Derivative"); axes[0].legend()
    idx=[0,2,4,5]; vals=[float(groups[i][0]["mean_hidden_derivative"]) for i in idx]
    axes[1].bar(["Fixed tanh","Fixed sigmoid","Zero tanh","Scaled tanh"],vals,color=[COLORS[i] for i in idx])
    axes[1].tick_params(axis="x",rotation=18)
    axes[1].set(title="Measured initial hidden derivative",ylabel="Mean over 16 preactivations",ylim=(0,1.1))
    save(fig,output/"activation_saturation.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir",type=Path,default=m.HERE/"results")
    parser.add_argument("--output-dir",type=Path,default=m.HERE/"results")
    args=parser.parse_args()
    render(args.evidence_dir,args.output_dir)
    print("Generated four evidence figures.")


if __name__=="__main__":
    main()
