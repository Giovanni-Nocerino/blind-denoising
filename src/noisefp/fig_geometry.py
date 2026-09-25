"""Figure: Z13 geometry is aligned with denoising decisions, not with corruption labels.

    python -m noisefp.fig_geometry --out outputs/sec3

(a) the same 1-NN retrieval, scored against the exact condition and against the decision class
(b-e) descriptor distance between two conditions vs the PSNR cost of substituting one's preferred
      denoiser for the other's, one panel per toolbox

Reads the cached descriptor tensor and the frozen PSNR tensors. No denoiser is executed.
"""
from __future__ import annotations
import argparse, os
import numpy as np

BLUE, VERMILLION, GREY, INK = "#0072B2", "#D55E00", "#9a9a9a", "#333333"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/sec3")
    ap.add_argument("--n-images", type=int, default=30)
    a = ap.parse_args(argv)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    from matplotlib.gridspec import GridSpec
    from scipy.stats import spearmanr
    from noisefp import bench
    from noisefp.z17 import REPRESENTATIONS

    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.alpha": .18, "grid.linewidth": .5,
                         "figure.facecolor": "white"})

    z = np.load(f"{a.out}/z17.npz", allow_pickle=True)
    Z = z["Z"][:, :, :a.n_images]
    doms, conds, lib, nov = bench.axes()
    idx = REPRESENTATIONS["Z13"]
    n_img = Z.shape[2]

    d = bench.frozen(); zn = list(d["zoo_neural"])
    TB = {"Operators":   d["P_classical"][:, :, :n_img],
          "Specialists": d["P_neural"][:, :, :n_img, 0:14],
          "Pretrained":  d["P_neural"][:, :, :n_img, 16:24]}
    mb = bench.mixed_best()
    if mb is not None:
        TB["Hybrid"] = mb[0][:, :, :n_img]
    ORDER = ["Operators", "Specialists", "Hybrid", "Pretrained"]
    TB = {k: TB[k] for k in ORDER if k in TB}

    rec1 = pd.read_csv(f"{a.out}/3_1_condition_recognition.csv").iloc[0]
    rec2 = pd.read_csv(f"{a.out}/3_2_decision_class.csv").set_index("toolbox")

    # --- the pairwise geometry: one distance per unordered pair, one cost per ORDERED pair
    C = Z[..., idx].mean(axis=(0, 2))                 # condition centroid, over domains and images
    C = (C - C.mean(0)) / (C.std(0) + 1e-12)
    n = len(conds)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    off = ii != jj
    D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))

    fig = plt.figure(figsize=(9.4, 5.5))
    gs = GridSpec(2, 4, height_ratios=[1.0, 1.15], hspace=.52, wspace=.28,
                  left=.07, right=.985, top=.90, bottom=.10)

    # ---------------- (a) exact condition vs decision class
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(TB)); w = .34
    exact = float(rec1["one_nn_top1"]); ch_exact = float(rec1["chance_top1"])
    dec = [float(rec2.loc[t, "one_nn"]) for t in TB]
    ax.bar(x - w/2 - .01, [exact]*len(TB), w, color=GREY, label="exact condition (40-way)")
    ax.bar(x + w/2 + .01, dec, w, color=BLUE, label="decision class")
    for k, t in enumerate(TB):
        ax.text(x[k] - w/2 - .01, exact + .025, f"{exact:.3f}", ha="center", fontsize=7.5,
                color="#555555")
        ax.text(x[k] + w/2 + .01, dec[k] + .025, f"{dec[k]:.3f}", ha="center", fontsize=8,
                fontweight="bold")
        # chance is different for every bar, so it is drawn per bar and named on the axis below
        ax.plot([x[k] - w - .01, x[k] - .01], [ch_exact]*2, color=INK, lw=1.1, ls=(0, (2.5, 2)),
                zorder=4, label="chance" if k == 0 else None)
        ax.plot([x[k] + .01, x[k] + w + .01], [float(rec2.loc[t, "chance"])]*2,
                color=INK, lw=1.1, ls=(0, (2.5, 2)), zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n{int(rec2.loc[t,'n_classes'])} decision classes" for t in TB],
                       fontsize=8)
    ax.set_ylim(0, 1.14); ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.set_ylabel("1-NN accuracy")
    ax.set_title("(a)  Retrieval scored against the corruption label vs the denoising decision",
                 loc="left", fontsize=9, pad=24)
    ax.legend(frameon=False, fontsize=7.8, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.005), handlelength=1.5, columnspacing=1.6)

    # ---------------- (b-e) distance vs substitution cost
    xmax = D[off].max() * 1.04
    for k, (tb, P) in enumerate(TB.items()):
        axk = fig.add_subplot(gs[1, k])
        best = P.mean(axis=(0, 2)).argmax(1)                       # m*(c)
        own = P.mean(axis=(0, 2))[np.arange(n), best]              # PSNR(m*(c_i), c_i)
        sub = P.mean(axis=(0, 2))[ii, best[jj]]                    # PSNR(m*(c_j), c_i)
        cost = own[:, None] - sub
        dv, cv = D[off], cost[off]
        same = (best[ii] == best[jj])[off]                         # same decision -> cost is 0
        rho = float(spearmanr(dv, cv).statistic)
        axk.axhline(0, color=GREY, lw=.8, zorder=1)
        axk.scatter(dv[same], cv[same], s=5, color=GREY, alpha=.30, linewidths=0, zorder=2,
                    label="same decision")
        axk.scatter(dv[~same], cv[~same], s=5, color=BLUE, alpha=.32, linewidths=0, zorder=3,
                    label="different decision")
        axk.set_xlim(0, xmax)
        axk.set_xlabel("Z13 distance" if k == 0 else "")
        if k == 0: axk.set_ylabel("substitution cost (dB)")
        axk.set_title(f"({'bcde'[k]})  {tb}\nSpearman $\\rho$ = {rho:+.3f}", loc="left",
                      fontsize=8.5, pad=5)
        if k == 0:
            axk.legend(frameon=False, fontsize=6.6, loc="upper left", handletextpad=.2,
                       markerscale=2.2, borderpad=.1, labelspacing=.25)

    fig.savefig(f"{a.out}/fig_geometry.pdf"); fig.savefig(f"{a.out}/fig_geometry.png", dpi=200)
    print(f"written {a.out}/fig_geometry.pdf and .png")


if __name__ == "__main__":
    main()
