"""Render four reproducible evidence figures from the recorded CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .svd_and_dimensionality_reduction import synthetic_image, thin_svd, truncate


def load(directory, name):
    with (directory/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return [float(r[key]) for r in rows]


def render(evidence, output):
    output.mkdir(parents=True, exist_ok=True)
    rows=load(evidence,"matrix_rank_sweep")
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.22,"figure.dpi":135})

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(output/f"{name}.png",dpi=160,bbox_inches="tight",facecolor="white")
        plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for name,color in [("known","#146e80"),("rank_deficient","#bc7632"),("repeated","#7565a3")]:
        r=[x for x in rows if x["case"]==name]
        axs[0].plot(values(r,"rank"),values(r,"frobenius_error"),"o-",color=color,label=name.replace("_"," "))
        axs[0].plot(values(r,"rank"),values(r,"theoretical_error"),"x",color="black")
    axs[0].set(xlabel="Retained rank",ylabel="Frobenius residual",title="Measured residual; × theoretical tail",xticks=range(4))
    axs[0].legend()
    r=[x for x in rows if x["case"]=="known"]
    axs[1].plot(values(r,"rank"),values(r,"frobenius_error"),"o-",label="Truncated SVD")
    axs[1].plot(values(r,"rank"),values(r,"baseline_error"),"s--",label="First-column baseline")
    axs[1].set(xlabel="Retained rank",ylabel="Frobenius residual",title="Optimal vs feasible comparator",xticks=range(4))
    axs[1].legend()
    save(fig,"rank_reconstruction")

    p=load(evidence,"pca_components")
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for idx,(case,label,color) in enumerate([("known_raw","Known","#146e80"),("scaled_raw","Scale-sensitive (raw)","#bc7632"),("scaled_standardized","Standardized","#7565a3")]):
        sel=[r for r in p if r["case"]==case]
        axs[0].bar(np.arange(1,4)+(idx-1)*.24,np.array(values(sel,"explained_ratio"))*100,.24,label=label,color=color)
    axs[0].set(xlabel="Principal component",ylabel="Explained variance (%)",xticks=[1,2,3],title="Scaling changes the variance objective")
    axs[0].legend(fontsize=8)
    t=[r for r in load(evidence,"pca_scores") if r["case"]=="known_raw"]
    negative=[r for r in t if float(r["pc3"])<0]
    positive=[r for r in t if float(r["pc3"])>0]
    axs[1].scatter(values(negative,"pc1"),values(negative,"pc2"),s=160,facecolors="none",edgecolors="#146e80",linewidths=2,label="PC3 < 0")
    axs[1].scatter(values(positive,"pc1"),values(positive,"pc2"),s=45,color="#bc7632",label="PC3 > 0")
    axs[1].set(xlabel="PC1 score",ylabel="PC2 score",title="PCA scores: pairs overlap in 2D")
    axs[1].legend(loc="center",fontsize=9)
    save(fig,"pca_variance_and_scores")

    a=synthetic_image()
    u,s,vt=thin_svd(a)
    fig,axs=plt.subplots(2,4,figsize=(12,6))
    for ax,k in zip(axs.flat,[None,1,2,4,8,16,24,32]):
        rec=a if k is None else truncate(u,s,vt,k)
        ax.imshow(rec,cmap="gray",vmin=0,vmax=1)
        ax.set_title("Original" if k is None else f"Rank {k}")
        ax.axis("off")
    fig.suptitle("Synthetic grayscale field — identical display range",fontsize=15)
    save(fig,"image_reconstructions")

    r=[x for x in rows if x["case"]=="image"]
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].plot(values(r,"rank"),values(r,"rmse"),"o-",color="#146e80")
    axs[0].set(xlabel="Retained rank",ylabel="Pixel RMSE (unclipped)",title="Reconstruction error")
    axs[1].plot(values(r,"rank"),values(r,"factor_values"),"o-",color="#bc7632",label="Factor scalar count")
    axs[1].axhline(1280,color="#444",linestyle="--",label="Dense scalar count")
    axs[1].axvspan(0,17,alpha=.10,color="green")
    axs[1].set(xlabel="Retained rank",ylabel="Stored scalar values",title="Storage savings only through rank 17")
    axs[1].legend()
    save(fig,"compression_tradeoff")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    render(args.evidence_dir,args.output_dir)
    print("Generated four evidence figures.")


if __name__=="__main__":
    main()
